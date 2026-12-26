"""Run offline with python -m unittest -v, including before installing resources."""
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from pathlib import Path
from app import audio, folder
from protocol import ASSETS, DATA, assets, passed, load, plan, sha, install
from verify import expected


class ProtocolTests(unittest.TestCase):
    def test_history(self):
        rows = expected('history')
        self.assertEqual(len(rows),270)
        self.assertEqual(sum(r['dsr'] for r in rows if r['arm']=='multi'),33)
        self.assertFalse(any(r['dsr'] for r in rows if r['arm']=='paper'))
        manifest = assets()
        for row in rows:
            for s in ('',str(row['seed'])):
                path = audio('history',row['item'],row['arm'],s)
                self.assertIn(path.relative_to(ASSETS).as_posix(),manifest)

    def test_schedule(self):
        study = plan('study')
        self.assertEqual(len(set(i for i,_ in study)),30)
        self.assertEqual(sum(len(s) for _,s in study),90)
        self.assertEqual(plan('full'),[(i,[42]) for i in range(979)])
        self.assertEqual(plan('one'),[(193,[12011])])
        for bad in (-1,979):
            with self.assertRaises(ValueError):
                plan('one',bad)

    def test_strict_thresholds(self):
        self.assertTrue(passed(.2499,2.999))
        self.assertFalse(passed(.25,2.99))
        self.assertFalse(passed(.24,3.0))

    def test_paths(self):
        for key in assets():
            self.assertFalse(Path(key).is_absolute())
            self.assertNotIn('..',Path(key).parts)
        for bad in ['../x','x/y','a\\b','', 'a'*65]:
            with self.assertRaises(ValueError):
                folder(bad)
        with self.assertRaises(ValueError):
            audio('history','../x','multi','')

    def test_mismatched_resource(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/'test.zip'
            with zipfile.ZipFile(target,'w') as z:
                z.writestr('test.bin',b'wrong')
            with patch('protocol.ASSETS',Path(d)),patch('protocol.assets',return_value={'test.bin':'invalid'}):
                with self.assertRaises(ValueError):
                    install(target)
                self.assertFalse((Path(d)/'test.bin').exists())

    @unittest.skipUnless((ASSETS/'corpus/rebuilt42/manifest.json').exists(),'resource package offline')
    def test_full_corpus(self):
        from dataset import validated_rows, registrations
        rows = validated_rows()
        groups = registrations(rows)
        self.assertTrue(all(len(v)==6 for v in groups.values()))
        for batch in ('broad','late'):
            for v in load(DATA/(batch+'_pairs.json')).values():
                self.assertEqual(v,dict(index=v['index'],**rows[v['index']]))
