import unittest
from pathlib import Path
import numpy as np
from core.dynamic_sfc import DynamicSFC, Job, advance
from core.sfc import SFC, VNF
from scripts.screen_queued_scenario import load_protocol


class TestDynamic(unittest.TestCase):
    def setUp(self):
        _, cfg = load_protocol(Path(__file__).resolve().parents[1]/'conf/scenarios/dynamic_sfc_v2.json')
        self.env = DynamicSFC(cfg)
        self.env.reset(seed=111)
        self.addCleanup(self.env.close)

    def job(self, seconds, deadline=10, bits=0):
        v=VNF(0,'Firewall',100,70,seconds*self.env.uavs[0].cpu_freq)
        task=SFC('a',0,0,deadline,[v])
        return Job(task,(0,),bits,0 if bits else seconds)

    def test_share_and_release(self):
        e=self.env; a=self.job(1,1); b=self.job(1,1.5); e.jobs=[a,b]
        done,late,busy,_=advance(e,0,1.5)
        self.assertEqual(done,[b.task]); self.assertEqual(late,[a.task])
        self.assertAlmostEqual(busy[0],1.5);self.assertEqual(b.task.finished_time,1.5)

    def test_transfer_resume(self):
        e=self.env;e._calculate_rate=lambda *args:100
        j=self.job(.5,bits=200);e.jobs=[j]
        advance(e,.5,2);self.assertAlmostEqual(j.bits,50)
        e._calculate_rate=lambda *args:50
        done,_,busy,_=advance(e,2.5,4)
        self.assertAlmostEqual(done[0].finished_time,4);self.assertAlmostEqual(busy[0],.5)

    def test_compute_resume_and_flight_expiry(self):
        e=self.env;a=self.job(2,2.2);b=self.job(2);e.jobs=[a,b]
        advance(e,.5,2);self.assertAlmostEqual(b.cpu,1.25)
        done,late,busy,_=advance(e,2.5,4)
        self.assertEqual(late,[a.task]);self.assertEqual(done[0].finished_time,3.75)
        self.assertAlmostEqual(busy[0],1.25)

    def test_cross_link_bill(self):
        e=self.env;e._calculate_rate=lambda *args:35
        a=self.job(.5);a.task.vnf_chain.append(VNF(1,'Firewall',70,20,1e8));a.route=(0,1);e.jobs=[a]
        _,_,_,tx=advance(e,.5,2);self.assertAlmostEqual(tx[0],e.config['UAV_P_TX_CROSS'])
        self.assertEqual(a.bits,35);done,_,_,tx=advance(e,2.5,4)
        self.assertAlmostEqual(tx[0],e.config['UAV_P_TX_CROSS']);self.assertAlmostEqual(done[0].finished_time,3.6)

    def test_conservation_and_masks(self):
        e=self.env;obs,_=e.reset(seed=112);settled=0;seen=set()
        for step in range(80):
            self.assertTrue(e.observation_space.contains(obs))
            before=dict((t.sfc_id,t) for _,t in e.current_cand_tasks[:e.K])
            obs,_,term,trunc,m=e.step(np.zeros(e.action_space.shape,np.float32))
            for name,route in m['mappings'].items():
                self.assertNotIn(name,seen);seen.add(name)
                for v,u in zip(before[name].vnf_chain,route):self.assertIn(v.vnf_type,e.support[u])
            settled+=sum(m[k] for k in ('completed','timeout','dropped','crash_failed'))
            self.assertEqual(settled+m['waiting']+m['carry'],len(e.episode_arrivals))
            self.assertFalse(term);self.assertEqual(trunc,step==79)
        self.assertEqual(settled,len(e.episode_arrivals));e.reset(seed=112);self.assertFalse(e.jobs)
