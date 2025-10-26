import time
import math

class GlobalClock:

    def __init__(self, slow_down=None):
        self.timestep = 1
        self.start_time = None
        self.current_time = 0
        self.running = False
        self.slow_down = slow_down

    def start(self):

        self.start_time = time.perf_counter()
        self.running = True

        while self.running:

            if self.slow_down == "ms":
                target = self.start_time + (self.current_time / 1000.0)
                now = time.perf_counter()
                sleep_time = target - now

                if sleep_time > 0:
                    time.sleep(sleep_time)

            elif self.slow_down == "sec":
                target = self.start_time + self.current_time
                now = time.perf_counter()
                sleep_time = target - now

                if sleep_time > 0:
                    time.sleep(sleep_time)

            self.current_time += self.timestep  # Advance time by one step

            yield self.current_time

            #print(f"t = {self.current_time} step")  # For testing: show current time step

    def stop(self):
        self.running = False


# Example usage
if __name__ == "__main__":

    clock = GlobalClock(slow_down="sec")

    threshold = 1000
    tau = 50  # Assume ms, s, or unlocked CPU clock. It's the ratio that matters. Tweakable.

    current = 800

    for t in clock.start():
        print(current)
        if current > 0:
            current *= math.exp(-1 / tau)  # Time passed = one timestep. This is the LEAK (decay).
