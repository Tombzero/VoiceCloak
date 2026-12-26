"""Batch control tests use a simulated device so they can run before installing CUDA."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

from app import hardware
from scheduler import batches, pick


class MockPanel:
    def __init__(self):
        self.model = SimpleNamespace(amp=False)

    def select(self, index):
        self.i = index


class AccelerationTests(unittest.TestCase):
    def test_detection(self):
        with patch('app.subprocess.check_output',return_value='Tesla T4, 15360, 14200, 15\n'):
            self.assertEqual(hardware()[0]['free'],14200)
        with patch('app.subprocess.check_output',side_effect=OSError):
            self.assertEqual(hardware(),[])

    def test_fastest_not_largest(self):
        self.assertEqual(pick([dict(batch=1,seconds=1.),dict(batch=2,seconds=0.7),
                               dict(batch=4,seconds=0.9),dict(batch=8,error='OOM')]),2)
        self.assertEqual(pick([dict(batch=1,error='OOM')]),0)

    def simulate(self, size, solve, state, pilot=False, amp=False):
        panel = MockPanel()
        panel.model.amp = amp
        cuda = SimpleNamespace(OutOfMemoryError=MemoryError,empty_cache=lambda:None,
             reset_peak_memory_stats=lambda:None,mem_get_info=lambda:(15*1024**3,16*1024**3),
             max_memory_allocated=lambda:2*1024**3,memory_allocated=lambda:1024**3,
             memory_reserved=lambda:1024**3,synchronize=lambda:None)
        modules = {'panel':SimpleNamespace(T=SimpleNamespace(cuda=cuda),device='cuda'),
                   'parallel_opt':SimpleNamespace(optimize=solve)}
        args = SimpleNamespace(method='multi',batch=size,pilot=pilot)
        items = [(j,i,[42]) for j,i in enumerate((7,8,10))]
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules,modules):
            yield from batches(panel,items,args,Path(d),lambda s:None,state)

    def test_oom_retry_preserves_order(self):
        state = {}
        def solve(ps,arm,report):
            if len(ps)>1:
                raise MemoryError
            return [ps[0].i*10]
        rows = list(self.simulate('2',solve,state))
        self.assertEqual([(row[3].i,row[4]['multi']) for row in rows],[(7,70),(8,80),(10,100)])
        self.assertEqual(state['batch'],1)
        self.assertTrue(state['fallback'])

    def test_precision_retry(self):
        state = {}
        def solve(ps,arm,report):
            if ps[0].model.amp:
                raise FloatingPointError
            return [p.i for p in ps]
        rows = list(self.simulate('2',solve,state,amp=True))
        self.assertTrue(state['precision_fallback'])
        self.assertEqual([r[-1] for r in rows],[2,2,1])

    def test_first_batch_pause(self):
        state = {}
        g = self.simulate('2',lambda ps,*a:[p.i for p in ps],state,pilot=True)
        self.assertEqual(next(g)[1],7)
        self.assertEqual(next(g)[1],8)
        with self.assertRaises(InterruptedError):
            next(g)
        self.assertIn('eta',state)

    def test_probe_versus_actual_work(self):
        state = {}
        calls = []
        def solve(ps,*args,steps=50):
            calls.append(steps)
            return [p.i for p in ps]
        results = list(self.simulate('auto',solve,state))
        self.assertEqual(calls[:3],[2,4,4])
        self.assertTrue(all(v==50 for v in calls[3:]))
        self.assertEqual(len(results),3)
