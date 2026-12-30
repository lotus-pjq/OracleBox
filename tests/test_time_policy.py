"""Opening-only cap, checked against the compiled time allocator."""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import local_server


class TimePolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manager = local_server.Manager(local_server.config())
    @classmethod
    def tearDownClass(cls):
        for client in (cls.manager.client,):
            client.close()
            client.proc.wait(timeout=10)
            for stream in (client.proc.stdin, client.proc.stdout, client.proc.stderr):
                stream.close()

    def plan(self, history, me, bank=900, total=900, cap=0):
        turn, moves, _ = local_server.apply(history)
        self.assertEqual(turn, me)
        self.manager.update_position(dict(moves=moves, engineSide=me,
            remaining_s=bank, total_s=total, game_id='time-policy-test',
            client='time-policy-test', revision=0, running=False, ponder=False))
        plan = self.manager.client.call(f'plan {cap}')
        return plan

    @staticmethod
    def opening():
        # Only horizontal edges: no boxes, so both players alternate naturally.
        return [dict(x=x, y=y) for y in range(0, 11, 2) for x in range(1, 11, 2)]

    def test_first_four_confirmed_moves_for_either_side_and_undo(self):
        edges = self.opening()
        for me in (0, 1):
            # Repeated sync, undo, and rebuilding history must not consume a move.
            for own in (0, 1, 2, 3, 3, 1, 0):
                with self.subTest(me=me, own=own):
                    plan = self.plan(edges[:2 * own + me], me)
                    self.assertGreater(plan['planned_s'], 0)
                    self.assertLessEqual(plan['planned_s'], 10.000001)
            self.assertGreater(self.plan(edges[:8 + me], me)['planned_s'], 10)

    def test_actual_opening_search_obeys_ten_second_limit(self):
        plan = self.plan([], 0)
        result = self.manager.client.call('go 0', timeout=20)
        self.assertLessEqual(result['debug']['planned_s'], 10)
        self.assertLessEqual(result['debug']['elapsed_s'], 10.5)
        move = result['response']
        local_server.apply([dict(x=move['x'], y=move['y'], player=0)])

    def test_capture_streak_counts_confirmed_own_moves(self):
        coordinates = [(1, 0), (1, 2), (0, 1), (3, 0), (3, 2), (4, 1), (2, 1), (5, 0)]
        history = [dict(x=x, y=y) for x, y in coordinates]
        # Black has played four edges and captured two boxes at ply seven.
        self.assertGreater(self.plan(history[:7], 0)['planned_s'], 10)
        # White has only played three edges at ply eight and still gets the cap.
        self.assertLessEqual(self.plan(history, 1)['planned_s'], 10)

    def test_short_clocks_manual_caps_and_exhaustion(self):
        edges = self.opening()
        for me in (0, 1):
            self.assertLessEqual(self.plan(edges[:me], me, cap=1)['planned_s'], 1)
            self.assertLessEqual(self.plan(edges[:me], me, total=90, bank=90)['planned_s'], 1)
            self.assertEqual(self.plan(edges[:me], me, bank=0)['planned_s'], 0)
            plan = self.plan(edges[:me], me, bank=.2)
            self.assertLessEqual(plan['planned_s'], max(0, .2-plan['output_guard_s']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
