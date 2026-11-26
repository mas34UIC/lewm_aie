import shutil
import itertools
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from aie4ml.feedback import copy_segments, scatter_body, gather_body
from .diagnostics import aie_flags, archive_diagnostics


class OptimizationTests(unittest.TestCase):
    def test_flags(self):
        self.assertEqual(aie_flags(),'--profile --display-run-interval=10000')
        self.assertEqual(aie_flags(display_interval_ns=0),'--profile')
        self.assertEqual(aie_flags(250000,20000,100000),
            '--profile --display-run-interval=20000 --simulation-cycle-timeout=250000 --hang-detect-time=100000')
        self.assertIn('--hang-detect-time=-1',aie_flags(hang_detect_ns=-1))
        for kwargs in ({'cycle_limit':0},{'cycle_limit':-1},{'display_interval_ns':-1},{'hang_detect_ns':0}):
            with self.assertRaises(ValueError): aie_flags(**kwargs)

    def test_generated_copy_semantics(self):
        # Host emulation checks generated indexing, not Vitis/API compatibility.
        compiler=shutil.which('g++')
        if not compiler: self.skipTest('g++ unavailable for generated-copy reference check')
        mappings=[list(range(768)),sum([list(range(r*192,r*192+32)) for r in range(4)],[]),
                  list(range(32))*2, list(range(48))+[-1]*16,
                  [-1]*3+list(range(5,50)),list(range(1,33)),[-1]*32]
        prelude='''#include <array>
#include <vector>
#include <iostream>
using int8=signed char;
struct Buffer { int8 v[1024]{}; int8* data(){return v;} };
namespace aie {
template<int N> std::array<int8,N> load_v(const int8* p){std::array<int8,N> a;for(int i=0;i<N;++i)a[i]=p[i];return a;}
template<typename T,int N> std::array<T,N> zeros(){return {};}
template<size_t N> void store_v(int8* p,const std::array<int8,N>& a){for(int i=0;i<N;++i)p[i]=a[i];}
}
template<size_t N> void writeincr(std::vector<int8>* out,const std::array<int8,N>& a){out->insert(out->end(),a.begin(),a.end());}
'''
        for mapping,buffered in itertools.product(mappings,(False,True)):
            with self.subTest(mapping=mapping[:4],buffered=buffered),tempfile.TemporaryDirectory() as tmp:
                for start,origin,count in copy_segments(mapping):
                    self.assertEqual(mapping[start:start+count],[-1]*count if origin<0 else list(range(origin,origin+count)))
                code=prelude+'int main(){Buffer frame,shard0; std::vector<int8> output;auto* shard=&output; alignas(32) int8 values[1024]{}; for(int i=0;i<1024;++i)frame.v[i]=(i%201)-100;\n'
                if buffered:code=code.replace('auto* shard=&output;', 'Buffer shard;')
                code+=scatter_body(mapping,buffered)
                if buffered:code+=f'output.assign(shard.data(),shard.data()+{len(mapping)});\n'
                code+='for(int i=0;i<output.size();++i)shard0.v[i]=output[i];\n'+gather_body(mapping,'shard0')
                code+='for(auto v:output)std::cout<<int(v)<<" ";std::cout<<"\\n";for(auto v:values)std::cout<<int(v)<<" ";}'
                root=Path(tmp);(root/'copy.cpp').write_text(code)
                subprocess.run([compiler,'-std=c++17',str(root/'copy.cpp'),'-o',str(root/'copy')],check=True,capture_output=True)
                lines=subprocess.check_output([str(root/'copy')],text=True).splitlines()
                expected=[0 if m<0 else m%201-100 for m in mapping]
                self.assertEqual(list(map(int,lines[0].split())),expected)
                gathered=np.zeros(1024,dtype=int)
                for m,v in zip(mapping,expected):
                    if m>=0:gathered[m]=v
                np.testing.assert_array_equal(list(map(int,lines[1].split())),gathered)
        self.assertNotIn('fragment',scatter_body(list(range(768))))
        self.assertIn('aie::store_v',gather_body(list(range(32)),'shard0'))
        self.assertIn('fragment',scatter_body(list(range(1,33))))

    def test_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); project=root/'build';project.mkdir()
            profile=project/'aiesimulator_output';profile.mkdir()
            (project/'log').write_text('aiesimulator --pkg-dir=./Work --profile\n[INFO] Simulation Finished, Sim result: 0 Total Simulation time 800 us, Wall clock time 865.93 s\n')
            row='10 75480 51.72% 7548 7548 7548 75480 51.72% 7548 7548 7548 528 1071 32 run _ZN17rollout_scatter_03run\n'
            (profile/'profile_funct_6_2.txt').write_text(row+row)
            lines=archive_diagnostics(project,root/'result','aie')
            self.assertEqual(sum('average cycles=7548' in l for l in lines),1)
            self.assertTrue(any('800 us' in l for l in lines))
            self.assertTrue((root/'result_diagnostics/profile_funct_6_2.txt').exists())
            self.assertTrue(any('blocking' in l for l in lines))


if __name__=='__main__':unittest.main()
