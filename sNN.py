import time
import math
import numpy as np
from matplotlib import pyplot as plt


class GlobalClock:

    def __init__(self, dtps_cap=None):
        self.timestep = 1
        self.start_time = None
        self.current_time = 0
        self.running = False
        self.dtps_cap = dtps_cap  # Timesteps per second. 1000 for Reality Coherence (assuming no CPU throttling).

    def start(self):

        self.start_time = time.perf_counter()
        self.running = True

        while self.running:

            if self.dtps_cap is not None:
                target = self.start_time + (self.current_time / self.dtps_cap)
                now = time.perf_counter()
                sleep_time = target - now

                if sleep_time > 0:
                    time.sleep(sleep_time)

            self.current_time += self.timestep  # Advance time by one step

            yield self.current_time

    def stop(self):
        self.running = False


def value_visualization(current_values):

    indices = np.arange(len(current_values))

    plt.figure()
    plt.plot(indices, current_values, marker='o', linestyle='-')
    plt.xlabel("Timestep")
    plt.ylabel("Value")
    plt.title("Visualization")
    plt.grid(True)
    plt.show()


# Example usage
if __name__ == "__main__":

    clock = GlobalClock()  # The way the clock and decays are designed, the arbitrary simulated time unit is ms.

    # Sample Spike train
    spike_times = [20, 21, 22, 23, 24, 30, 50]
    T = 100  # Assume T timesteps for testing.
    spikes = np.zeros(T)
    for ts in spike_times:
        spikes[ts] = 1

    # Decay factors

    rise_tau = 2
    decay_tau = 10
    membrane_tau = 20
    threshold_tau = 20

    # Alpha and membrane fixed variables.

    rise_decay = math.exp(-1 / rise_tau)
    decay_decay = math.exp(-1 / decay_tau)  # Synaptic decay
    membrane_decay = math.exp(-1 / membrane_tau)  # Leak
    alpha_b_y = 1 - decay_decay
    alpha_b_current = 1 - membrane_decay

    x = 0.0  # Local synaptic activation (tracks recent impulses)
    y = 0.0  # PSP

    # Threshold dynamics

    threshold_rest = 1  # Baseline threshold
    threshold = threshold_rest  # Initial threshold
    threshold_decay = math.exp(-1 / threshold_tau)
    threshold_jump = threshold_rest * 0.1

    current = 0  # Membrane current
    hard_refractory = 0  # It will be 2ms (simulated)
    current_values = []
    threshold_values = []
    weight = 10

    for t in clock.start():

        x *= rise_decay

        try:
            if spikes[t] == 1:
                x += weight
        except:
            print("train ended")
            clock.stop()
            value_visualization(current_values)
            value_visualization(threshold_values)

        y = y * decay_decay + x * alpha_b_y

        current = current * membrane_decay + y * alpha_b_current

        threshold = threshold_rest + (threshold - threshold_rest) * threshold_decay

        if hard_refractory != 0:
            hard_refractory -= 1
        else:
            if current > threshold:
                print(f"SPIKE, {t}, {current}, {threshold}")
                current = 0  # ONLY the membrane current
                hard_refractory = 2  # ms refractory period
                threshold += threshold_jump

        current_values.append(current)
        threshold_values.append(threshold)
