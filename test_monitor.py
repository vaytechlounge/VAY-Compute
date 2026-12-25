import unittest

from monitor import render


class Monitor(unittest.TestCase):
    def test_empty(self):
        frame = render(dict(workers=[], jobs=[]), 7)
        self.assertIn('0/0', frame)
        self.assertIn('Job 7', frame)

    def test_focus_and_sanitize(self):
        worker = dict(name='node', online=0, cpu=8, gpu='RTX 4090')
        job = dict(id=1, task='train', state='running', step=5, attempt=2,
                   worker='node', log='epoch five\x1b[2J')
        snapshot = dict(workers=[worker], jobs=[job, dict(job, id=2, log='other')])
        frame = render(snapshot, 1)
        for value in ['offline', 'RTX 4090', '5/20', 'epoch five', 'running 2']:
            self.assertIn(value, frame)
        self.assertNotIn('other', frame)
        self.assertNotIn('\x1b', frame)
        self.assertNotIn('epoch five', render(snapshot))
