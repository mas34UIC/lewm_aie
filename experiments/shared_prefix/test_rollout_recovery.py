"""Placement emission and preservation of results when optional reporting fails."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .test_rollout import (constrain_qkv_memory, save_numerical_results,
                           optional_report, preserve_diagnostics)

class RecoveryTests(unittest.TestCase):
    def test_override_is_narrow_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);(p/'src').mkdir()
            original=('class top_graph {\nprivate:\n'
                      '  adf::shared_buffer<int8_t> buffer_qkv_raw;\n'
                      'public:\n  top_graph() {\n    graph_plan<Cfg\n'
                      '    >::configure(*this);\n  }\n};\n')
            (p/'src/top_graph.h').write_text(original)
            wrapper='class dut_graph {};\n'
            (p/'app.cpp').write_text(wrapper)
            self.assertIsNone(constrain_qkv_memory(p,None))
            self.assertEqual((p/'src/top_graph.h').read_text(),original)
            for bad in [(37,0),(-1,0),(35,2)]:
                with self.assertRaises(ValueError):constrain_qkv_memory(p,bad)
            result=constrain_qkv_memory(p,(35,1))
            self.assertEqual((result['column'],result['row'],result['address']),(35,1,0))
            text=(p/'src/top_graph.h').read_text()
            self.assertEqual((p/'app.cpp').read_text(),wrapper)
            self.assertNotIn('dut.buffer_qkv_raw',text)
            self.assertLess(text.index('>::configure(*this);'),text.index('adf::location<adf::buffer>'))
            self.assertEqual(text.count('adf::location<adf::buffer>'),1)
            self.assertIn('adf::address(35, 1, 0)',text)
            # Only the injected lines differ; existing wrapper behavior is untouched.
            self.assertEqual('\n'.join(line for line in text.splitlines() if 'D2 QKV' not in line and 'adf::location<' not in line)+'\n',original)
            with self.assertRaises(ValueError):constrain_qkv_memory(p,(35,1))

    def test_results_survive_optional_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'result';lines=['seed_inputs: True']
            data=root/'aiesimulator_output/data';data.mkdir(parents=True)
            (data/'feedback_input.txt').write_text('1 2 3\n')
            save_numerical_results(archive,{'outputs':np.zeros(1)}, {'seed':True},lines)
            def fail_report(*args):
                self.assertIn('seed_inputs: True',archive.with_suffix('.txt').read_text())
                self.assertTrue(archive.with_suffix('.npz').exists())
                raise RuntimeError('report unavailable')
            with patch('aie4ml.report.report',side_effect=fail_report):optional_report(root,archive,lines)
            with patch('experiments.shared_prefix.test_rollout.archive_diagnostics',side_effect=OSError('copy failed')):
                preserve_diagnostics(root,archive,'aie',lines)
            text=archive.with_suffix('.txt').read_text()
            self.assertIn('seed_inputs: True',text)
            self.assertIn('Optional resource report failed',text)
            self.assertIn('Optional diagnostics failed',text)
            self.assertTrue((root/'result_feedback_input.txt').exists())

    def test_failed_numerics_saved_and_still_raise(self):
        with tempfile.TemporaryDirectory() as directory:
            archive=Path(directory)/'result'
            with self.assertRaises(AssertionError):
                save_numerical_results(archive,{'outputs':np.zeros(1)}, {'seed':False},['seed_inputs: False'])
            self.assertIn('False',archive.with_suffix('.txt').read_text())

if __name__=='__main__':unittest.main()
