import tempfile,unittest,subprocess,sys,json
from pathlib import Path
import numpy as np
from visual_debias.spatial_pq import SpatialPQCodec,SpatialPQIndex
from visual_debias.spatial_pq_collection import SpatialPQCollection
from visual_debias.adaptive_search import IOProfile,plan_page_ranges,AdaptiveSearcher,CollectionSearcher,_RangeReader,PAGE

class TestPlanner(unittest.TestCase):
    def test_coalesce_cost_cap_and_tail(self):
        low=IOProfile(0,1e6,max_request_bytes=4*PAGE)
        high=IOProfile(.01,1e6,max_request_bytes=4*PAGE)
        file=6*PAGE+123
        self.assertEqual(plan_page_ranges([0,2,3,6],file,low),[(0,PAGE),(2*PAGE,2*PAGE),(6*PAGE,123)])
        self.assertEqual(plan_page_ranges([0,2,3,6],file,high),[(0,4*PAGE),(6*PAGE,123)])
        self.assertEqual(plan_page_ranges([],file,high),[])
        with self.assertRaises(ValueError):plan_page_ranges([7],file,high)
        with self.assertRaises(ValueError):IOProfile(float("nan"),1e6)
    def test_additive_optimal_without_cap(self):
        rng=np.random.default_rng(42);p=IOProfile(.005,1e6,max_request_bytes=64*PAGE)
        for _ in range(25):
            pages=np.sort(rng.choice(15,5,replace=False));best=float("inf")
            # Exhaust all ways to join the four intervening gaps.
            for mask in range(16):
                runs=[];a=b=int(pages[0])
                for j,x in enumerate(pages[1:]):
                    if mask&(1<<j):b=int(x)
                    else:runs.append((a*PAGE,(b-a+1)*PAGE));a=b=int(x)
                runs.append((a*PAGE,(b-a+1)*PAGE))
                best=min(best,p.cost(sum(n for _,n in runs),len(runs)))
            actual=plan_page_ranges(pages,16*PAGE,p)
            self.assertAlmostEqual(p.cost(sum(n for _,n in actual),len(actual)),best)

class TestAdaptive(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.root=Path(self.d.name)
        rng=np.random.default_rng(9);self.x=rng.normal(size=(45,67,24)).astype(np.float32)
        self.y=rng.normal(size=(29,37,24)).astype(np.float32)+3.0
        self.codec=SpatialPQCodec.fit([self.x],rank=20,block_size=7,centroids=32,samples_per_map=600,iterations=3)
        for n,x in [('a',self.x),('b',self.y),('c',self.x[:5,:8])]:
            with self.codec.encode(x,self.root/n):pass
    def tearDown(self):self.d.cleanup()
    def test_exact_modes_with_small_budget_and_mirror(self):
        with SpatialPQIndex.open(self.root/'a') as idx:
            profile=IOProfile(.01,1e6,max_request_bytes=2*PAGE,cache_bytes=2*PAGE,small_full_bytes=0)
            payload=(idx.path/'suffix.npy').read_bytes();reader=lambda offset,count:payload[offset:offset+count]
            for q in self.x.reshape(-1,24)[::500]:
                ref=idx.search(q,k=10,mode="full")
                for mode in ("full","certified","adaptive"):
                    result=AdaptiveSearcher(idx,profile,read_at=reader).search(q,mode=mode)
                    np.testing.assert_array_equal(result.coordinates,ref.coordinates)
                    np.testing.assert_allclose(result.scores,ref.scores,atol=1e-12,rtol=0)
            with _RangeReader(idx,profile,reader) as r:
                rows=np.array([0,820,821,822,900,100,1024,3000,0])
                np.testing.assert_array_equal(r.rows(rows),idx.suffix[rows])
            with self.assertRaises(IOError):AdaptiveSearcher(idx,profile,read_at=lambda o,n:b'').search(self.x[0,0])
    def test_resident_batch_exact_and_real_transfer_accounting(self):
        with SpatialPQIndex.open(self.root/"a") as idx:
            profile=IOProfile(.003,1e6,cache_bytes=64*PAGE,small_full_bytes=0)
            source=(idx.path/"suffix.npy").read_bytes()
            physical=[]
            def read(o,n):
                physical.append(n);return source[o:o+n]
            queries=self.x.reshape(-1,24)[::400]
            eng=AdaptiveSearcher(idx,profile,read_at=read)
            for mode in ("never","always","adaptive"):
                physical.clear();r=eng.search_batch(queries,cache_policy=mode)
                self.assertEqual(sum(physical),r.read_bytes)
                self.assertEqual(len(physical),r.range_requests)
                if mode=="always":self.assertEqual(r.cached_after_queries,0);self.assertEqual(r.cache_load_bytes,idx.suffix.size)
                if mode=="never":self.assertIsNone(r.cached_after_queries)
                for q,z in zip(queries,r.results):
                    ref=idx.search(q,mode="full")
                    np.testing.assert_array_equal(ref.coordinates,z.coordinates)
                    np.testing.assert_allclose(ref.scores,z.scores,rtol=0,atol=1e-12)
            with self.assertRaises(ValueError):
                AdaptiveSearcher(idx,IOProfile(cache_bytes=2*PAGE)).search_batch(queries,cache_policy="always")
    def test_cli(self):
        coll=SpatialPQCollection.pack({"a":self.root/"a","b":self.root/"b"},self.root/"cli-packed")
        qpath=self.root/"q.npy";np.save(qpath,self.x[0,0])
        def run(*args):
            r=subprocess.run([sys.executable,"-m","visual_debias.spatial_pq_cli",*map(str,args)],capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            return json.loads(r.stdout)
        ref=run("search",self.root/"a",qpath,"--mode","full")
        adapt=run("search",self.root/"a",qpath,"--mode","adaptive","--request-ms","2")
        self.assertEqual(ref["coordinates_yx"],adapt["coordinates_yx"])
        r=run("collection-search",coll.path,qpath,"--mode","full","--max-open-scenes","1")
        v=run("collection-search",coll.path,qpath,"--mode","adaptive","--max-open-scenes","1")
        self.assertEqual(r["scenes"],v["scenes"])
        self.assertEqual(r["coordinates_yx"],v["coordinates_yx"])
        np.testing.assert_allclose(r["scores"],v["scores"],atol=1e-12)
        qp=self.root/"qs.npy";np.save(qp,np.stack([self.x[0,0],self.x[1,1]]))
        batch=run("search-batch",self.root/"a",qp,"--cache-policy","always")
        self.assertEqual(batch["cached_after_queries"],0)
        self.assertEqual(batch["results"][0]["coordinates_yx"],ref["coordinates_yx"])
    def test_global_prune_exact_and_ties(self):
        coll=SpatialPQCollection.pack({'c':self.root/'c','b':self.root/'b','a':self.root/'a','tie':self.root/'a'},self.root/'packed')
        profile=IOProfile(.001,1e7,max_request_bytes=3*PAGE,cache_bytes=8*PAGE,small_full_bytes=0)
        with CollectionSearcher(coll,profile,max_open_scenes=2) as s:
            for q,k in [(self.x[0,0],10),(self.y[1,2],100),(self.x[4,5],50)]:
                expected=[]
                for name in sorted(coll.names):
                    with coll.open_index(name) as idx:
                        r=idx.search(q,k=min(k,len(idx.prefix)),mode="full")
                        expected.extend((float(v),name,int(y),int(x)) for v,(y,x) in zip(r.scores,r.coordinates))
                expected.sort(key=lambda r:(-r[0],r[1],r[2],r[3]));expected=expected[:k]
                for mode in ('full','certified','adaptive'):
                    r=s.search(q,k,mode=mode)
                    self.assertEqual(r.scenes,tuple(x[1] for x in expected))
                    np.testing.assert_array_equal(r.coordinates,np.array([(x[2],x[3]) for x in expected]))
                    np.testing.assert_allclose(r.scores,[x[0] for x in expected],atol=1e-12,rtol=0)
                    self.assertLessEqual(len(s.indexes),2)
        with self.assertRaises(ValueError):s.search(self.x[0,0])
if __name__=='__main__':unittest.main()
