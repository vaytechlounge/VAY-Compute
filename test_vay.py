import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import vay


class Cluster(unittest.TestCase):
    def setUp(self):
        self.db = vay.connect(':memory:')
        self.addCleanup(self.db.close)

    def call(self, route, now=0, **data):
        return vay.dispatch(self.db, '/' + route, data, now)

    def poll(self, name='a', now=0, gpu='', cpu=4, docker=True):
        return self.call('poll', now, name=name, gpu=gpu, cpu=cpu, docker=docker)

    def test_cancel_pending(self):
        self.call('submit', task='train', cpu=1, gpu=0)
        for _ in range(2):
            self.assertEqual(self.call('cancel', id=1)['state'], 'cancelled')
        self.assertFalse(self.poll())
        self.assertEqual(self.call('cancel', id=2)['state'], 'missing')
        with self.assertRaises(ValueError):
            self.call('cancel', id=True)

    def test_cancel_fences_attempt(self):
        self.call('submit', task='train', cpu=1, gpu=0)
        self.poll()
        report = dict(name='a', id=1, attempt=1, step=1, value=1, log='1')
        self.call('report', state='running', **report)
        self.call('cancel', id=1)
        self.assertFalse(self.call('report', state='done', **report)['accepted'])
        self.assertFalse(self.poll(now=45))
        job = self.call('status', 46)['jobs'][0]
        self.assertEqual((job['state'], job['step']), ('cancelled', 1))

    def test_cancel_keeps_result(self):
        self.call('submit', task='train', cpu=1, gpu=0)
        self.poll()
        self.call('report', name='a', id=1, attempt=1, step=20, value=3, log='', state='done')
        self.assertEqual(self.call('cancel', id=1)['state'], 'done')

    def test_resources(self):
        self.call('submit', task='container', cpu=4, gpu=1)
        self.call('submit', task='train', cpu=1, gpu=0)
        self.assertEqual(self.poll()['id'], 2)
        self.assertFalse(self.poll('b', gpu='RTX', cpu=2))
        self.assertFalse(self.poll('b', gpu='RTX', docker=False))
        self.assertEqual(self.poll('b', gpu='RTX')['id'], 1)

    def test_resume(self):
        self.call('submit', task='train', cpu=1, gpu=0)
        self.poll()
        report = dict(name='a', id=1, attempt=1, step=8, value=2.9, log='8', state='running')
        self.call('report', 4, **report)
        self.assertFalse(self.poll('b', 31))
        job = self.poll('b', 35)
        self.assertEqual((job['step'], job['value']), (8, 2.9))
        self.assertFalse(self.call('report', 36, **report)['accepted'])
        self.assertFalse(self.call('status', 36)['workers'][0]['online'])

    def test_retry_limit(self):
        self.call('submit', task='train', cpu=1, gpu=0)
        for i in range(3):
            self.assertEqual(self.poll(now=i*31)['attempt'], i+1)
        self.assertEqual(self.call('status', 94)['jobs'][0]['state'], 'failed')

    def test_one_slot(self):
        for _ in range(2):
            self.call('submit', task='train', cpu=1, gpu=0)
        self.poll()
        self.assertFalse(self.poll())
        self.assertEqual(self.poll('b')['id'], 2)

    @unittest.skipUnless(os.name == 'posix', 'Shell fixture')
    def test_container_output(self):
        self.call('submit', task='container', cpu=2, gpu=1)
        with tempfile.TemporaryDirectory() as d, patch.object(vay, 'post', return_value={'accepted': True}) as post:
            exe = Path(d) / 'docker'
            exe.write_text('#!/bin/sh\nprintf "%100000s" x\necho "$@"\n')
            exe.chmod(0o700)
            with patch.dict(os.environ, PATH=d):
                vay.execute(self.poll(gpu='RTX'), 'a', 'local:demo')
            result = post.call_args.kwargs
            self.assertEqual(result['state'], 'done')
            self.assertIn('--network=none', result['log'])
            self.assertIn('--gpus device=0 local:demo', result['log'])
