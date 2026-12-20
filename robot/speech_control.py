"""Local speech recognition, remote text decisions, local speech output."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import sys
import subprocess
import tempfile
import numpy as np
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
from motion import Motion

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
WORDS=('你能听见我说话吗','现在向左转','往前走一下，让我看看','刚才你做了什么')
PROMPT='你好，小星。我们正在用中文聊天。'

class Brain:
    def __init__(self):
        import torch, whisper
        from dh import DigitalHuman
        torch.set_num_threads(4)
        self.asr=whisper.load_model('base',device='cpu',download_root=str(ROOT/'models/whisper'))
        from dialogue import Conversation
        self.mind=DigitalHuman()
        self.conversation=Conversation(self.mind)

    def decode(self,audio):
        if len(audio)<4000 or np.max(np.abs(audio))<.012 or np.std(audio)<.002:
            return ''
        return self.asr.transcribe(audio,language='zh',fp16=False,temperature=0,
                                  initial_prompt=PROMPT)['text'].strip()

    def hear(self,text,previous=None):
        return self.conversation.respond(text,previous)

def sample(word):
    import soundfile
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'command.wav'
        subprocess.run(['say','-v','Tingting','-r','155','-o',str(path),
                        '--data-format=LEI16@16000','小星，'+word],check=True,timeout=6)
        audio,rate=soundfile.read(path,dtype='float32')
        assert rate==16000 and audio.size
        return audio

class Voice:
    def __init__(self):
        import sounddevice as sd
        self.sd=sd
        self.pool=ThreadPoolExecutor(1)
        self.brain=self.pool.submit(Brain)
        self.stream=self.pending=None
        self.demo=[]
        self.status='Loading Whisper + Xiaoxing'
        self.until=0
        self.motion=None
        self.previous=None
        self.handsfree=False
        self.speaker=None
        self.playing=False
        self.last_loud=None
        self.index=0

    def speak(self,reply):
        print('小星',reply,flush=True)
        try:
            self.speaker=subprocess.Popen(['say','-v','Tingting','-r','190',' '+reply[:200]])
        except OSError:
            self.status='Speech output unavailable'

    def cancel(self):
        self.handsfree=False
        if self.speaker is not None:
            if self.speaker.poll() is None:
                self.speaker.terminate()
            self.speaker=None
        if self.playing:
            self.sd.stop()
            self.playing=False
        self.demo=[]
        self.until=0
        self.motion=None
        if self.pending:
            self.pending.cancel()
            self.pending=None
        if self.stream:
            self.stream.close()
            self.stream=None
        self.status='Ready'

    def start_demo(self):
        self.cancel()
        self.demo=list(WORDS)
        self.until=time.monotonic()+1

    def press(self,auto=False):
        if not auto:
            self.cancel()
        self.last_loud=None
        self.index=0
        self.chunks=[]
        chunks=self.chunks
        try:
            devices=self.sd.query_devices()
            device=next((i for i,x in enumerate(devices) if x['max_input_channels'] and 'macbook' in x['name'].lower()),None)
            info=self.sd.query_devices(device,kind='input')
            self.rate=int(info['default_samplerate'])
            print("V down",info['name'],self.rate,flush=True)
            self.stream=self.sd.InputStream(device=device,samplerate=self.rate,channels=1,dtype='float32',
                callback=lambda data,*_:chunks.append(data[:,0].copy()))
            self.stream.start()
            self.started=time.monotonic()
            self.status='Listening'
        except Exception as exc:
            self.cancel()
            print(exc,flush=True)
            self.status='Microphone unavailable'

    def release(self):
        if self.stream:
            self.stream.close()
            self.stream=None
            audio=np.concatenate(self.chunks) if self.chunks else np.zeros(0)
            self.chunks=[]
            print("V up",round(len(audio)/self.rate,2),"s peak",round(float(np.max(np.abs(audio),initial=0)),4),flush=True)
            if len(audio)<self.rate*.25:
                self.status='Too short - hold V while speaking'
                return
            from scipy.signal import resample_poly
            audio=resample_poly(audio,16000,self.rate)
            if np.max(np.abs(audio))<.001 or np.std(audio)<.00015:
                self.status='No mic signal'
                return
            self.submit(audio*min(12.,.85/np.max(np.abs(audio))))

    def submit(self,audio):
        self.status='Recognizing'
        self.pending=self.pool.submit(lambda:self.brain.result().decode(audio))
        self.expires=time.monotonic()+12

    def synthetic(self,word):
        audio=sample(word)
        try:
            self.sd.play(audio,16000,blocking=True)
        except Exception as exc:
            print('Playback failed:',exc,flush=True)
        return self.brain.result().decode(audio)

    def poll(self):
        now=time.monotonic()
        if self.speaker is not None:
            result=self.speaker.poll()
            if result is not None:
                print('Speech output exit',result,flush=True)
                self.speaker=None
                self.until=now+.5
        if self.stream and self.chunks:
            peak=max(float(np.max(np.abs(a))) for a in self.chunks[-5:])
            self.status=f"Listening | MIC {peak:.4f} | {now-self.started:.1f}s"
            if self.handsfree:
                recent=self.chunks[self.index:]
                self.index+=len(recent)
                if any(np.std(a)>.004 for a in recent):
                    self.last_loud=now
                if self.last_loud is None:
                    if len(self.chunks)>60:
                        del self.chunks[:30]
                        self.index-=30
                    self.started=now
                elif now-self.last_loud>.85:
                    self.release()
        if self.stream and now-self.started>10:
            self.release()
        if self.brain.done() and self.brain.exception():
            self.status='Brain failed: check console'
            return None
        if not self.brain.done():
            return None
        if self.status.startswith('Loading'):
            self.status='Ready'
        if self.motion or self.stream or self.speaker is not None:
            return None
        if self.pending:
            if now>=self.expires:
                self.cancel()
                self.status='Expired'
                return 'stop'
            if self.pending.done():
                task,self.pending=self.pending,None
                try:
                    result=task.result()
                    if isinstance(result,str):
                        self.playing=False
                        if not result:
                            self.status='No speech'
                            return 'stop'
                        print('ASR',result,flush=True)
                        self.status='Thinking | DeepSeek'
                        self.pending=self.pool.submit(self.brain.result().hear,result,self.previous)
                        self.expires=now+22
                        return 'stop'
                    reply,action=result
                    print('Validated plan',action,flush=True)
                    self.speak(reply)
                except Exception as exc:
                    print('Conversation error',type(exc).__name__,flush=True)
                    self.cancel()
                    self.speak('这次没有得到有效回复，我先停下。')
                    self.status='Recognition failed'
                    return 'stop'
                if not action or action[0][0]=='stop':
                    self.status='Speaking'
                    self.until=now+.6
                    return 'stop'
                self.motion=Motion(action)
                self.status=' > '.join(f'{k} {v:g}' for k,v in action)
                return 'stop'
        elif self.demo and now>=self.until+.4:
            self.status='Synthetic voice test'
            self.playing=True
            self.pending=self.pool.submit(self.synthetic,self.demo.pop(0))
            self.expires=now+15
        elif self.handsfree and now>=self.until:
            self.press(auto=True)
        elif self.status=='Speaking' and self.speaker is None:
            self.status='Ready'
        return None

    def advance(self,d):
        cmd=self.motion.step(d)
        if self.motion.finished:
            self.previous=self.motion.finished
        if cmd is None:
            self.motion=None
            self.until=time.monotonic()
            self.status='Ready'
            return 'stop'
        return cmd

    def close(self):
        self.cancel()
        self.pool.shutdown(wait=False,cancel_futures=True)
