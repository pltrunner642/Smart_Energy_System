
try:
    from env import SmartEnergyEnv
    print("Import successful")
    env = SmartEnergyEnv()
    print("Env initialized successfully")
    obs = env.reset()[0]
    print(f"Reset successful, obs shape: {obs.shape}")
except Exception as e:
    import traceback
    traceback.print_exc()
