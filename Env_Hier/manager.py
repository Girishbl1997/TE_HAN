import os
import time
import subprocess
import sys
import signal

CARLA_EXE_PATH = r"C:/sim/CarlaUE4.exe"

#TOTAL_TIMESTEPS = 30000 #1_000_000
SEEDS = [1, 2, 3, 4, 5]

#CARLA_SH = os.environ.get("CARLA_ROOT","/home/carla") + "/CarlaUE4.sh" 
PORT = int(os.environ.get("CARLA_PORT", "2000"))
ARMS = ["C"] #"A", "B","C"

def kill_carla():
    print("Clearing memory: Force closing CARLA server...")
    os.system("taskkill /F /IM CarlaUE4.exe /T 2>NUL")
    os.system("taskkill /F /IM CarlaServer.exe /T 2>NUL")
    #os.system(f"pkill -9 -f 'carla-rpc-port={PORT}'")  #for linux
    time.sleep(3)

def start_carla():
    print(f"Booting CARLA server on port {PORT}...", flush=True)
    #logpath = os.path.join(os.environ.get("WS","."), "logs",f"carla_{PORT}.log")
    #logf = open(logpath, "w")
    subprocess.Popen([CARLA_EXE_PATH, "-quality-level=Low"])# "-RenderOffScreen" ]) 
    #subprocess.Popen([CARLA_SH, "-RenderOffScreen", "-nosound", f"-carla-rpc-port={PORT}"],
    #                 env={**os.environ, "SDL_VIDEODRIVER":"offscreen"}, stdout=logf, stderr=subprocess.STDOUT)  # for linux
    time.sleep(40) 

def run_eval(arm, seed):
     print(f" Eval arm {arm} | seed {seed} ", flush=True)
     child_env = {**os.environ, "EVAL_ARM": str(arm), "SHOW_PREVIEW":"1"}
     result = subprocess.run(["python", "evaluate_run.py", str(seed), str(PORT)], env=child_env)
     if result.returncode !=0:
          print(f"eval failed(arm {arm} seed{seed}): rc={result.returncode}")
          kill_carla()
          sys.exit(1)

def run_training(SEED):

    print(f"Launching training | seed {SEED} |")
    try:
        result = subprocess.run(["python", "train_L1.py", str(SEED)])
        if result.returncode != 0:
            print(f"Training script encountered an error:{result.returncode}")
            kill_carla(); sys.exit(1)

    except KeyboardInterrupt:
        print("Training interrupted by user. Shutting down CARLA server.")
        kill_carla()
        sys.exit(0)

if __name__ == "__main__":
    
        #print(f"Starting Pipeline: seeds =  ")
        signal.signal(signal.SIGTERM, lambda*_: (kill_carla(), sys.exit(0)))
        if os.path.exists("eval_results"):
             os.remove("eval_results.csv")
        kill_carla()
        start_carla()
        try:
             for arm in ARMS:
                  for seed in SEEDS:
                       run_eval(arm, seed)
                       kill_carla()
                       start_carla()

        except KeyboardInterrupt:
             print("Interrupted by user. Shutting down CARLA server.")
        finally:
             kill_carla()
        print("\n ALL 15 cells done")

        # for SEED in SEEDS:
        #     #SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
        #     kill_carla()
        #     print(f"[seed {SEED} ] ")       
        #     start_carla()
        #     run_training(SEED)
        #     kill_carla()
        
        # print(f"\n ALL SEEDS COMPLETE. {TOTAL_TIMESTEPS} timesteps/seed x {len(SEEDS)} seeds.")