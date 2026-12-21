"""Interactive GLFW display. Keep graphics on the macOS main thread."""
import time
import glfw
import mujoco as mj

def show(m,drive,command,voice_mode=False,spoken_demo=False):
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    win=glfw.create_window(1050,720,'WALL-E  |  MuJoCo  |  Xiaoxing AI' if voice_mode else 'WALL-E  |  MuJoCo  |  Live',None,None)
    if not win:
        glfw.terminate()
        raise RuntimeError("No display")
    glfw.make_context_current(win)
    glfw.swap_interval(1)
    d=mj.MjData(m)
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth=72
    cam.elevation=-17
    cam.distance=1.53
    cam.lookat[:]=(0,-.26,.31)
    opt=mj.MjvOption()
    scene=mj.MjvScene(m,maxgeom=2000)
    ctx=mj.MjrContext(m,mj.mjtFontScale.mjFONTSCALE_150)
    voice=None
    if voice_mode:
        from speech_control import Voice
        voice=Voice()
        if spoken_demo:
            voice.start_demo()
    mode='stop' if voice else 'demo'
    held=None
    def key(w,k,scan,event,mods):
        nonlocal mode,held
        if k==glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win,True)
        if voice and k==glfw.KEY_H and event==glfw.PRESS:
            new_mode=voice.cycle_mode()
            mode,held='stop',None
            print('Listen mode:',new_mode,flush=True)
            return
        if voice and k==glfw.KEY_SPACE and event==glfw.PRESS:
            voice.emergency_stop()
            mode,held='stop',None
            return
        if voice and k in (glfw.KEY_V,glfw.KEY_T):
            if event==glfw.PRESS:
                mode,held='stop',None
                if k==glfw.KEY_V:
                    if voice.stream:
                        voice.release()
                    else:
                        voice.press()
                else:
                    voice.start_demo()
            elif event==glfw.RELEASE and k==glfw.KEY_V and voice.stream and time.monotonic()-voice.started>.30:
                voice.release()
            return
        cmd=command(k)
        if voice and cmd and event==glfw.PRESS:
            voice.cancel()
        if event==glfw.RELEASE and held==k:
            mode,held='stop',None
        elif event==glfw.PRESS and cmd:
            if cmd in ('demo','reset'):
                mj.mj_resetData(m,d)
                mj.mj_forward(m,d)
            mode='stop' if cmd=='reset' else cmd
            held=k if cmd in ('forward','back','left','right') else None
    glfw.set_key_callback(win,key)
    last=time.monotonic()
    acc=0
    action='stop'
    reported=set()
    try:
        mj.mj_forward(m,d)
        while not glfw.window_should_close(win):
            glfw.poll_events()
            if voice:
                received=voice.poll()
                if received:
                    mode=received
                    print('Simulation',mode,d.qpos[:2].round(3),'yaw quaternion',round(d.qpos[6],3),flush=True)
            now=time.monotonic()
            acc+=min(now-last,.12)
            last=now
            while acc>=m.opt.timestep:
                if mode=='demo' and d.time>=12:
                    mj.mj_resetData(m,d)
                if voice and voice.motion:
                    next_mode=voice.advance(d)
                    if mode!=next_mode:
                        print('Voice drive',next_mode,d.qpos[:2].round(3),round(d.qpos[6],3),flush=True)
                    mode=next_mode
                action=drive(d,mode)
                if voice and voice.motion and mode!='stop' and hasattr(voice,'drive_speed'):
                    d.ctrl[:2]*=voice.drive_speed()
                mj.mj_step(m,d)
                acc-=m.opt.timestep
            cam.lookat[0]=d.qpos[0]
            cam.lookat[1]=d.qpos[1] if voice else d.qpos[1]*.55-.13
            mj.mjv_updateScene(m,d,opt,None,cam,mj.mjtCatBit.mjCAT_ALL,scene)
            view=mj.MjrRect(0,0,*glfw.get_framebuffer_size(win))
            mj.mjr_render(view,scene,ctx)
            mj.mjr_overlay(mj.mjtFont.mjFONT_BIG,mj.mjtGridPos.mjGRID_TOPLEFT,view,
                f"WALL-E   /   {'AUTO' if mode=='demo' else 'MANUAL'}   /   {action.upper()}",
                None,ctx)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_BOTTOMLEFT,view,
                "WASD / Arrows   Drive     Space   Stop     R   Reset     P   Demo     Esc   Exit",None,ctx)
            if voice:
                lm=voice.listen_mode().upper()
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_TOPRIGHT,view,
                    f'H: {lm}  |  V: Talk  |  T: Test  |  Space: Stop\n{voice.status}',None,ctx)
            glfw.swap_buffers(win)
            if mode=="demo" and int(d.time) not in reported:
                reported.add(int(d.time))
                print("Rendered",view.width,view.height,action,d.qpos[:2].round(3),flush=True)
    finally:
        if voice:
            voice.close()
        ctx.free()
        glfw.terminate()
