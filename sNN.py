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
    spike_times = [20]
    T = 100  # Assume T timesteps for testing.
    spikes = np.zeros(T)
    for ts in spike_times:
        spikes[ts] = 1

    # Alpha fixed variables.

    tau_decay = 20  # Assume ms, s, or unlocked CPU clock. It's the ratio that matters. Tweakable. FOR DECAY.
    decay = math.exp(-1 / tau_decay)  # The decay. Time passed = one timestep.

    alpha_tau = 5
    alpha_decay = math.exp(-1 / alpha_tau)  # The tau represents the PEAK. Changing it widens the alpha.
    alpha_b = 1 - alpha_decay

    x = 0.0  # fast trace (will track recent impulses)
    y = 0.0

    '''
    alpha_decay = (-1/tau) * (math.exp(1-(t-tau)))
    tau_r = 10.0  # alpha rise time
    tau_d = 50.0  # alpha decay time

    alpha_r = math.exp(-1 / tau_r)
    alpha_d = math.exp(-1 / tau_d)

    x_r = 0.0
    x_d = 0.0
    '''

    threshold = 1000
    current = 800.0  # Initial membrane potential (is this viable?)
    current_values = []
    weight = 100

    for t in clock.start():
        print(current)

        x *= alpha_decay  # Synaptic decay
        #y *= alpha_decay

        try:
            if spikes[t] == 1:
                x += weight
        except:
            print("train ended")
            clock.stop()
            current_visualization(current_values)

        #y += (1 / alpha_tau) * x  # Synaptic rise. Changing tau doesn't change the shape, only the current.

        y = y * alpha_decay + x * alpha_b

        #current = current * decay + y
        current = y

        current_values.append(current)
