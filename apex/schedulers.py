import math


class SchedulerBase:
    def __init__(self, initial_value=1.0, final_value=0.05, n_steps=10):
        self.initial_value = initial_value
        self.final_value = final_value
        self.n_steps = n_steps

    def get_value(self, step):
        raise NotImplementedError("Subclasses must implement this method.")

    def get_values_list(self, n_steps):
        return [self.get_value(step) for step in range(n_steps + 1)]


class ExponentialDecay(SchedulerBase):
    def __init__(self, initial_value=1.0, final_value=0.05, n_steps=10):
        super().__init__(initial_value, final_value, n_steps)
        self.gamma = (final_value / initial_value) ** (1 / n_steps)

    def get_value(self, step):
        return self.initial_value * (self.gamma**step)


class LinearDecay(SchedulerBase):
    def __init__(self, initial_value=1.0, final_value=0.05, n_steps=10):
        super().__init__(initial_value, final_value, n_steps)
        self.slope = (initial_value - final_value) / n_steps

    def get_value(self, step):
        return max(self.final_value, self.initial_value - self.slope * step)


class LogDecay(SchedulerBase):
    def __init__(self, initial_value=1.0, final_value=0.05, n_steps=10, c=0.1):
        super().__init__(initial_value, final_value, n_steps)
        self.c = c

    def get_value(self, step):
        return self.final_value + (self.initial_value - self.final_value) * (
            math.log(1 + self.c * (self.n_steps - step))
            / math.log(1 + self.c * self.n_steps)
        )


schedulers = {
    "exp": ExponentialDecay,
    "lin": LinearDecay,
    "log": LogDecay,
}
