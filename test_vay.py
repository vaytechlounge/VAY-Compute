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
