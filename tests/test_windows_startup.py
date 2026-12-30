r"""Real Windows engine, bundled model, and HTTP bridge startup regression.

Run from the package root: python tests\test_windows_startup.py
"""
import json
import os
import pathlib
import sys
import threading
import unittest
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import local_server


@unittest.skipUnless(os.name == 'nt', 'requires the Windows toolchain')
class WindowsStartupTest(unittest.TestCase):
    def test_model_load_and_http_move(self):
        manager = local_server.Manager(local_server.config())
        def close_engine():
            manager.client.close()
            manager.client.proc.wait(timeout=10)
            for stream in (manager.client.proc.stdin, manager.client.proc.stdout,
                           manager.client.proc.stderr):
                stream.close()

        self.addCleanup(close_engine)
        self.addCleanup(manager.cancel)
        expected_id = (ROOT / 'data/weights.bin').read_bytes()[20:52].hex()
        self.assertTrue(manager.client.ready['model_loaded'])
        self.assertEqual(manager.client.ready['model_source_id'], expected_id)

        server = local_server.ThreadingHTTPServer(('127.0.0.1', 0), local_server.Handler)
        server.manager = manager
        self.addCleanup(server.server_close)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 5)
        self.addCleanup(server.shutdown)
        base = f'http://127.0.0.1:{server.server_port}'
        # Ignore system proxy settings for this loopback-only service.
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def request(path, data=None):
            body = None if data is None else json.dumps(data).encode('utf-8')
            req = urllib.request.Request(base + path, data=body,
                                         headers={'Content-Type': 'application/json'})
            with http.open(req, timeout=30) as response:
                self.assertEqual(response.status, 200)
                return response.read()

        status = json.loads(request('/api/status'))
        self.assertTrue(status['ready'])
        self.assertTrue(status['model_loaded'])
        self.assertEqual(request('/'), (ROOT / 'OracleBox_National15.html').read_bytes())
        position = dict(moves=[], engineSide=0, remaining_s=900, total_s=900,
                        game_id='startup-smoke', client='startup-smoke', revision=1,
                        running=False, ponder=False, max_seconds=1)
        self.assertTrue(json.loads(request('/api/position', position))['ok'])
        result = json.loads(request('/api/think', position))
        self.assertTrue(result['result']['ok'])
        move = result['result']['response']
        local_server.apply([dict(x=move['x'], y=move['y'], player=0)])
        self.assertTrue(json.loads(request('/api/status'))['ready'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
