"""Run the online speech-to-pose smoke test without a microphone or window."""
import math
import mujoco
from sim import drive, model
from motion import Motion
from speech_control import Brain, sample


def check():
    brain=Brain()
    m=model()
    d=mujoco.MjData(m)
    WORDS=('先前进半米再左转九十度','向右转九十度','往后退半米','停止')
    expected=[[('forward',.5),('left',90)],[('right',90)],[('back',.5)],[('stop',0)]]
    for phrase,want in zip(WORDS,expected,strict=True):
        heard=brain.decode(sample(phrase))
        reply,actions=brain.hear(heard)
        assert reply
        if phrase=="停止" and not actions:
            continue
        assert actions==want,(phrase,heard,actions)
        sequence=Motion(actions)
        for _ in range(6000):
            cmd=sequence.step(d)
            if cmd is None:
                break
            drive(d,cmd)
            mujoco.mj_step(m,d)
        else:
            raise AssertionError('Motion timeout')
        print('xy',d.qpos[:2].round(3),'yaw',round(math.degrees(2*math.atan2(d.qpos[6],d.qpos[3])),2))
    assert math.hypot(*d.qpos[:2])<.025


if __name__=='__main__':
    check()
