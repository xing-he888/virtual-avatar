import unittest
from concurrent.futures import Future
from unittest.mock import Mock
from speech_control import Voice
from natural import plan

class SpeechTest(unittest.TestCase):
    def test_commands(self):
        self.assertEqual([(plan(t) or [(None,0)])[0][0] for t in '小星，前进。 后退 左转 右转 停止 不要前进 左转吗 前进后退'.split()],
                         ['forward','back','left','right','stop',None,None,None])

    def pending_voice(self):
        v=Voice.__new__(Voice)
        v.brain=Future()
        v.brain.set_result(Mock())
        v.stream=None
        v.status='Recognizing'
        v.motion=None
        v.speaker=None
        v.handsfree=v.playing=False
        v.demo=[]
        v.pending=Future()
        v.pending.set_running_or_notify_cancel()
        v.expires=0
        return v

    def test_late_result(self):
        v=self.pending_voice()
        old=v.pending
        v.cancel()
        old.set_result('前进')
        self.assertIsNone(v.poll())
        v.brain.result().hear.assert_not_called()

    def test_expiry(self):
        v=self.pending_voice()
        v.pending.set_result('前进')
        self.assertEqual(v.poll(),'stop')
        v.brain.result().hear.assert_not_called()

if __name__=='__main__':
    unittest.main()
