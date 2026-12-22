class DigitalOutputDevice:
    def __init__(self, pin, active_high=True, initial_value=False, **k):
        self.pin, self.value = pin, initial_value

    def on(self):
        self.value = 1

    def off(self):
        self.value = 0

    def close(self):
        pass


class PWMOutputDevice(DigitalOutputDevice):
    def __init__(self, pin, frequency=100, initial_value=0, **k):
        super().__init__(pin, initial_value=initial_value)
