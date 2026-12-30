#!/usr/bin/env python3
"""常驻本地引擎桥；Python标准库，真实模型只在进程启动时加载一次。"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import queue
import shutil
import subprocess
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = pathlib.Path(__file__).resolve().parent


def apply(moves):
    used, boxes, scores, turn, out = set(), set(), [0, 0], 0, []
    if not isinstance(moves, list) or len(moves) > 60:
        raise ValueError('历史应为至多60条边的列表')
    for move in moves:
        x, y = move.get('x'), move.get('y')
        if type(x) is not int or type(y) is not int or not (0 <= x <= 10 and 0 <= y <= 10 and (x+y) % 2 == 1):
            raise ValueError('非法边坐标')
        if (x, y) in used or move.get('player', turn) != turn:
            raise ValueError('重复边或行棋方错误')
        used.add((x, y))
        gain = 0
        for r in range(5):
            for c in range(5):
                a, b = 2*c+1, 2*r+1
                if (c, r) not in boxes and {(a, b-1), (a, b+1), (a-1, b), (a+1, b)} <= used:
                    boxes.add((c, r))
                    gain += 1
        scores[turn] += gain
        out.append(dict(x=x, y=y, player=turn, gain=gain))
        if not gain:
            turn ^= 1
    return turn, out, scores


def config():
    c = json.loads((ROOT/'engine_config.json').read_text(encoding='utf-8-sig'))
    binary = c.get('executable', 'auto')
    if binary == 'auto':
        binary = 'bin/national15_windows.exe' if os.name == 'nt' else 'bin/national15_linux'
    c['executable'] = str((ROOT/binary).resolve())
    c['model'] = str((ROOT/c.get('model', 'data/weights.bin')).resolve())
    return c


def build_if_needed(c):
    if pathlib.Path(c['executable']).is_file():
        return
    pathlib.Path(c['executable']).parent.mkdir(parents=True, exist_ok=True)
    compiler = shutil.which('g++')
    if not compiler:
        raise RuntimeError('未找到本机可执行文件或g++；请安装支持 C++17 的 g++')
    command = [compiler, '-std=c++17', '-O3', '-DNDEBUG', '-pthread', str(ROOT/'national15.cpp'), '-o', c['executable']]
    if os.name == 'nt':
        command += ['-static', '-static-libgcc', '-static-libstdc++']
    print('Building National15 engine ...', flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


class EngineClient:
    def __init__(self, cfg):
        self.send_lock = threading.Lock()
        self.wait_lock = threading.Lock()
        self.waiters = {}
        self.sequence = 0
        self.ready_event = threading.Event()
        self.ready = None
        self.progress = {}
        self.stderr = deque(maxlen=50)
        build_if_needed(cfg)
        if not pathlib.Path(cfg['model']).is_file():
            raise RuntimeError('缺少data/weights.bin')
        args = [cfg['executable'], '--model', cfg['model'], '--ttmb', str(cfg.get('tt_mb', 128)), '--nodes', str(cfg.get('nodes', 300000)), '--cache-entries', str(cfg.get('nn_cache_entries', 262144))]
        self.proc = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._errors, daemon=True).start()
        if not self.ready_event.wait(60) or not self.ready:
            self.proc.kill()
            raise RuntimeError('引擎加载失败：' + ''.join(self.stderr)[-2000:])

    def _errors(self):
        for line in self.proc.stderr:
            self.stderr.append(line)

    def _read(self):
        for line in self.proc.stdout:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get('ready'):
                self.ready = data
                self.ready_event.set()
            elif data.get('event'):
                self.progress = {**data, 'started_at': time.monotonic()}
            else:
                with self.wait_lock:
                    target = self.waiters.get(data.get('id'))
                if target:
                    target.put(data)
        self.ready_event.set()
        with self.wait_lock:
            for target in self.waiters.values():
                target.put({'ok': False, 'error': '引擎进程退出：' + ''.join(self.stderr)[-1500:]})

    def send(self, text, target=None, stop_event=None):
        with self.send_lock:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError('搜索已取消')
            if self.proc.poll() is not None:
                raise RuntimeError('引擎进程已退出，请重启本地服务')
            self.sequence += 1
            rid = self.sequence
            if target is not None:
                with self.wait_lock:
                    self.waiters[rid] = target
            self.proc.stdin.write(f'{rid} {text}\n')
            self.proc.stdin.flush()
            return rid

    def start(self, text, stop_event=None):
        inbox = queue.Queue()
        rid = self.send(text, inbox, stop_event)
        return rid, inbox

    def wait(self, ticket, timeout=210):
        rid, inbox = ticket
        try:
            result = inbox.get(timeout=timeout)
            if not result.get('ok'):
                raise RuntimeError(result.get('error', '引擎错误'))
            return result
        except queue.Empty:
            self.stop()
            raise RuntimeError('引擎响应超时，请保留日志并重启服务')
        finally:
            with self.wait_lock:
                self.waiters.pop(rid, None)

    def call(self, text, timeout=210, stop_event=None):
        return self.wait(self.start(text, stop_event), timeout)

    def stop(self):
        if self.proc.poll() is None:
            self.send('stop')

    def close(self):
        if self.proc.poll() is None:
            try:
                self.call('quit', timeout=8)
                self.proc.wait(timeout=8)
            except Exception:
                self.proc.kill()


class Manager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.client = EngineClient(cfg)
        self.transition = threading.Lock()
        self.operation = threading.Lock()
        self.meta = threading.Lock()
        self.ponder_stop = threading.Event()
        self.active_stop = threading.Event()
        self.ponder_thread = None
        self.position = None
        self.latest = {}
        self.last_debug = {}
        self.ponder_debug = {}
        self.running = False
        self.go_started = 0.0
        self.error = None

    def _intent(self, data):
        client = str(data.get('client', 'default'))[:100]
        revision = data.get('revision', 0)
        if type(revision) is not int or revision < 0:
            raise ValueError('位置版本错误')
        with self.meta:
            if revision < self.latest.get(client, -1):
                raise ValueError('过期的位置请求已丢弃')
            self.latest[client] = revision
        return client, revision

    def _current(self, p):
        with self.meta:
            if p['revision'] < self.latest.get(p['client'], -1):
                raise ValueError('位置已更新，本次请求作废')

    def _halt(self):
        self.ponder_stop.set()
        self.active_stop.set()
        self.client.stop()

    def cancel(self, data=None):
        if data and 'client' in data:
            try:
                client, revision = self._intent(data)
            except ValueError:
                return {'stopped': False, 'stale': True}
        else:
            client, revision = None, None
        with self.transition:
            if client is not None:
                with self.meta:
                    stale = revision < self.latest.get(client, -1)
                position = self.position
                if stale or (position and (position['client'] != client or position['game_id'] != str(data.get('game_id')))):
                    return {'stopped': False, 'stale': True}
            self._halt()
        return {'stopped': True}

    def _stop_and_join(self):
        self._halt()
        thread = self.ponder_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError('后台搜索未及时停止，请重启本地服务')
        self.ponder_thread = None

    def validate(self, data):
        turn, moves, scores = apply(data.get('moves'))
        me, bank, total = data.get('engineSide'), data.get('remaining_s'), data.get('total_s')
        if type(me) is not int or me not in (0, 1):
            raise ValueError('我方执棋配置错误')
        if type(bank) not in (int, float) or type(total) not in (int, float) or not math.isfinite(bank) or not math.isfinite(total) or not (0 <= bank <= total <= 10800) or total < 1:
            raise ValueError('时钟数据不正确')
        # Validate the whole body before registering a new intent.
        client, revision = self._intent(data)
        game_id = str(data.get('game_id', 'game'))[:100]
        game = int.from_bytes(hashlib.sha256(game_id.encode()).digest()[:8], 'little')
        body = json.dumps([(m['x'], m['y'], m['player']) for m in moves], separators=(',', ':'))
        position = int.from_bytes(hashlib.sha256((str(game)+':'+body).encode()).digest()[:8], 'little')
        return dict(turn=turn, moves=moves, scores=scores, me=me, bank=bank, total=total, game=game, game_id=game_id, key=body, version=position, client=client, revision=revision)

    def _sync(self, p):
        self._current(p)
        tail = ' '.join(f"{m['x']} {m['y']} {m['player']}" for m in p['moves'])
        response = self.client.call(f"sync {p['game']} {p['version']} {p['me']} {p['bank']:.6f} {p['total']:.6f} {len(p['moves'])} {tail}", timeout=15)
        if response['turn'] != p['turn'] or response['scores'] != p['scores']:
            raise RuntimeError('UI与引擎棋盘校验失败')
        if self.position is None or self.position['game_id'] != p['game_id']:
            self.last_debug, self.ponder_debug = {}, {}
        self.position = p
        self.error = None

    def update_position(self, data):
        p = self.validate(data)
        with self.transition:
            self._current(p)
            self._stop_and_join()
            with self.operation:
                self._sync(p)
                self._current(p)
                want = bool(data.get('running')) and bool(data.get('ponder', self.cfg.get('ponder', True))) and p['turn'] != p['me'] and len(p['moves']) < 60 and p['bank'] > 0
                if want:
                    self.ponder_stop = threading.Event()
                    self.ponder_thread = threading.Thread(target=self._ponder, args=(p, self.ponder_stop), daemon=True)
                    self.ponder_thread.start()
        return {'ok': True, 'turn': p['turn'], 'scores': p['scores'], 'pondering': want, 'position_id': str(p['version']), 'revision': p['revision']}

    def _ponder(self, p, event):
        try:
            while not event.is_set():
                with self.operation:
                    if event.is_set() or self.position['version'] != p['version']:
                        break
                    # Check cancellation while holding the command send lock so a
                    # late ponder command cannot overtake its stop command.
                    result = self.client.call('ponder 1.0', timeout=15, stop_event=event)
                    self.ponder_debug = result.get('debug', {})
                    if self.ponder_debug.get('proven') or self.ponder_debug.get('method') == 'forced_capture':
                        break
                event.wait(.01)
        except Exception as exc:
            if not event.is_set():
                self.error = str(exc)

    def think(self, data):
        cap = data.get('max_seconds', 0)
        if type(cap) not in (int, float) or not math.isfinite(cap) or not (0 <= cap <= 180):
            raise ValueError('单步上限必须为0至180秒，0表示自适应')
        p = self.validate(data)
        if p['turn'] != p['me'] or len(p['moves']) == 60 or p['bank'] <= 0:
            raise ValueError('当前不能请求我方着法')
        # Serialize the transition, but release it while waiting for search.
        # The go command must be sent before a newer cancel can enter.
        with self.transition:
            self._current(p)
            self._stop_and_join()
            self.operation.acquire()
            try:
                self._sync(p)
                self._current(p)
                self.active_stop = threading.Event()
                self.running, self.go_started = True, time.monotonic()
                self.client.progress = {}
                ticket = self.client.start(f'go {cap:.6f}', self.active_stop)
            except Exception:
                self.running = False
                self.operation.release()
                raise
        try:
            result = self.client.wait(ticket, timeout=210)
            move = result['response']
            apply(p['moves'] + [dict(x=move['x'], y=move['y'], player=p['me'])])
            self.last_debug = result.get('debug', {})
            result['position_id'] = str(result['position_id'])
            return {'result': result, 'wall_s': round(time.monotonic()-self.go_started, 4), 'pid': self.client.proc.pid, 'revision': p['revision']}
        finally:
            self.running = False
            self.operation.release()

    def status(self):
        thread, info, p = self.ponder_thread, self.client.progress, self.position
        alive = self.client.proc.poll() is None
        context = {k: p[k] for k in ('client', 'revision', 'game_id', 'key')} if p else None
        return {'configured': True, 'ready': alive, 'baseline': 'National15 v3 · Cycle3548 SWA FP32', 'mode': 'persistent-900s', 'pid': self.client.proc.pid, 'model_loaded': alive, 'position': context, 'pondering': bool(alive and thread and thread.is_alive() and not self.ponder_stop.is_set()), 'thinking': alive and self.running, 'elapsed_s': max(0, time.monotonic()-self.go_started) if self.running else 0, 'planned_s': info.get('planned_s'), 'debug': self.last_debug, 'ponder_debug': self.ponder_debug, 'error': self.error if alive else '引擎进程已退出，请重启启动器'}


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        if self.headers.get('Host') not in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'):
            return False
        origin = self.headers.get('Origin')
        if origin in (None, 'null'):
            return True
        p = urlparse(origin)
        return p.hostname in ('localhost', '127.0.0.1') and p.port == self.server.server_port

    def common_headers(self):
        origin = self.headers.get('Origin')
        if origin:
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Vary', 'Origin')
        self.send_header('Cache-Control', 'no-store')

    def reply(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.common_headers()
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self):
        if not self.allowed():
            self.send_error(403)
            return
        self.send_response(204)
        self.common_headers()
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Access-Control-Allow-Methods', 'GET,POST,OPTIONS')
        self.end_headers()

    def do_GET(self):
        if not self.allowed():
            self.send_error(403)
            return
        path = urlparse(self.path).path
        if path == '/api/status':
            self.reply(self.server.manager.status())
        elif path in ('/', '/OracleBox_National15.html'):
            raw = (ROOT/'OracleBox_National15.html').read_bytes()
            self.send_response(200)
            self.common_headers()
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.allowed():
            self.send_error(403)
            return
        try:
            path = urlparse(self.path).path
            if path in ('/api/cancel', '/api/stop'):
                size = int(self.headers.get('Content-Length', 0))
                if not 0 <= size < 32000:
                    raise ValueError('请求格式错误')
                data = json.loads(self.rfile.read(size)) if size else None
                self.reply(self.server.manager.cancel(data))
                return
            size = int(self.headers.get('Content-Length', 0))
            if not (0 < size < 32000) or 'application/json' not in self.headers.get('Content-Type', ''):
                raise ValueError('请求格式错误')
            data = json.loads(self.rfile.read(size))
            if path == '/api/position':
                result = self.server.manager.update_position(data)
            elif path == '/api/think':
                result = self.server.manager.think(data)
            else:
                self.send_error(404)
                return
            self.reply(result)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try:
                self.reply({'error': str(exc)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def log_message(self, fmt, *args):
        print(time.strftime('%H:%M:%S'), fmt % args, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    print('Loading Cycle3548 SWA ...', flush=True)
    manager = Manager(config())
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.manager = manager
    print(f'OracleBox National15: http://127.0.0.1:{args.port}/', flush=True)
    if not args.no_browser:
        webbrowser.open(f'http://127.0.0.1:{args.port}/')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.cancel()
        manager.client.close()
        server.server_close()


if __name__ == '__main__':
    main()
