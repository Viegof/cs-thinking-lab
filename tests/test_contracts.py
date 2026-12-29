"""Private cross-checks and public grader mutation tests."""
import itertools, json, math, random, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.paths import replay,brute
from experiments.p2_cpu import verify_expr
from p1.starter import edit,shortest
from p2.starter import search
from p3.starter import evaluate,gradients,profile
from p4.starter import weighted
from p5.starter import sample

class Contracts(unittest.TestCase):
    def test_replay(self):
        for a,b in itertools.product(['','x','xx','xy','yx','🐍x'],repeat=2):
            c,s=edit(a,b)
            self.assertEqual(c,replay(a,b,s))
            self.assertEqual(c,brute(a,b))
        for s in ('M','I','D','RM','', '?'):
            with self.assertRaises(ValueError):replay('x','y',s)

    def test_dag(self):
        r=random.Random(81)
        for i in range(100):
            order=r.sample(range(7),7)
            edges=[(u,v,r.randrange(-8,8)) for u,v in itertools.combinations(order,2) if r.random()<.5]
            def paths(u):
                if u==order[-1]:return [(0,[u])]
                return [(w+cost,[u]+p) for a,b,w in edges if a==u for cost,p in paths(b)]
            all_paths=paths(order[0])
            value,path=shortest(7,edges,order[0],order[-1])
            self.assertEqual(value,min((v for v,p in all_paths),default=math.inf))
            self.assertIn((value,path),all_paths or [(math.inf,[])])

    def test_beam(self):
        for budget in range(5):
            calls=[]
            def neighbors(x):
                calls.append(x)
                return [x,x+1,x+1,x+2]
            path,n=search(0,6,neighbors,budget,'beam',width=1,h=lambda x:-x)
            self.assertEqual(len(calls),n)
            self.assertLessEqual(n,budget)
            self.assertEqual(bool(path),budget>=3)

    def test_verifier(self):
        self.assertTrue(verify_expr('(3+3)*(2+2)',[2,2,3,3]))
        self.assertFalse(verify_expr('24',[2,2,3,3]))
        for expr in ['sum([24])','24/0','-(-24)','2**3']:
            with self.assertRaises(ValueError):verify_expr(expr,[24])

    def test_slots(self):
        nodes={'u':('mul','x','x'),'z':('mul','u','u')}
        for policy in ('keep','recompute'):
            self.assertEqual(profile(nodes,{'x':2},'z',1,policy),({'x':32},1,3))
            with self.assertRaises(ValueError):profile(nodes,{'x':2},'z',0,policy)
        for graph in (nodes,dict(reversed(list(nodes.items())))):
            self.assertEqual(evaluate(graph,{'x':2},'z'),16)
            self.assertEqual(gradients(graph,{'x':2},'z'),{'x':32})

    def test_invariants(self):
        for shift in (-1000,0,1000):
            self.assertAlmostEqual(weighted(iter([iter([(shift,2)]),iter([(shift+math.log(2),5)])])),4)
        self.assertEqual(sample(iter(range(50)),7,10),sample(iter(range(50)),7,10))

    def test_mutants(self):
        for i,level,definition in [(1,'D','def gradient(c,g):return [[0]]'),
                (2,'A','def search(*args,**kw):return [],0'),
                (3,'B','def gradients(g,x,t):return dict.fromkeys(x,0)'),
                (4,'A','def stats(xs):return 2,2.,1.'),
                (5,'A','def sample(xs,k,s):return list(set(xs))[:k]')]:
            with tempfile.TemporaryDirectory() as temp:
                dst=Path(temp)
                for f in ('grade.py','check.py','gpu.py'):shutil.copy(ROOT/f,dst)
                shutil.copytree(ROOT/f'p{i}',dst/f'p{i}')
                with (dst/f'p{i}/starter.py').open('a') as f:f.write('\n'+definition+'\n')
                proc=subprocess.run([sys.executable,'grade.py',str(i),'--level',level,'--json'],cwd=dst,capture_output=True,text=True)
                self.assertEqual(proc.returncode,1)
                row=json.loads(proc.stdout)['levels'][0]
                self.assertGreater(row['counts']['FAIL'],0)
                self.assertLess(row['earned'],row['auto_max'])
