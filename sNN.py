import time
import math
import numpy as np
from matplotlib import pyplot as plt


class GlobalClock:

    def __init__(self, fps_cap=None):
        self.timestep = 1
        self.start_time = None
        self.current_time = 0
        self.running = False
        self.fps_cap = fps_cap

    def start(self):

        self.start_time = time.perf_counter()
        self.running = True

        while self.running:

            if self.fps_cap is not None:
                target = self.start_time + (self.current_time / self.fps_cap)
                now = time.perf_counter()
                sleep_time = target - now

                if sleep_time > 0:
                    time.sleep(sleep_time)

            self.current_time += self.timestep  # Advance time by one step

            yield self.current_time

            #print(f"t = {self.current_time} step")  # For testing: show current time step

    def stop(self):
        self.running = False


def current_visualization(current_values):

    indices = np.arange(len(current_values))

    plt.figure()
    plt.plot(indices, current_values, marker='o', linestyle='-')
    plt.xlabel("Timestep")
    plt.ylabel("Current")
    plt.title("Membrane Current")
    plt.grid(True)
    plt.show()


# Example usage
if __name__ == "__main__":

    clock = GlobalClock()

    # Sample Spike train
    spike_times = [50]
    T = 500  # Assume 20 seconds for testing.
    spikes = np.zeros(T)
    for ts in spike_times:
        spikes[ts] = 1

    ts = np.inf  # Time of spike

    threshold = 1000

    tau = 20  # Assume ms, s, or unlocked CPU clock. It's the ratio that matters. Tweakable. FOR DECAY.
    decay = math.exp(-1 / tau)  # The decay. Time passed = one timestep.


    tau_r = 2.0  # alpha rise time
    tau_d = 10.0  # alpha decay time

    alpha_r = math.exp(-1 / tau_r)
    alpha_d = math.exp(-1 / tau_d)

    x_r = 0.0
    x_d = 0.0

    current = 800.0  # Initial membrane potential
    current_values = []
    weight = 500.0

    for t in clock.start():
        print(current)

        if current > 0:
            #current *= decay  # This is the LEAK (decay).
            try:
                if spikes[t] == 1:
                    ts = t
                    initial_current = current
            except:
                print("train ended")
                clock.stop()
                current_visualization(current_values)

            #current = weight * (math.exp(-(t - st) / tau_d) - math.exp(-(t - st) / tau_r))
            if t > ts:
                current = initial_current + weight * (((t - ts) / 75) * math.exp(-(t - ts) / 75))

            current_values.append(current)
