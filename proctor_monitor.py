import time


class ProctorMonitor:

    def __init__(self):
        self.start_time = None
        self.alert_triggered = False

        
        self.allowed_time = 1   


    def check_attention(self, direction):

        if direction in ["LEFT", "RIGHT"]:

            if self.start_time is None:
                self.start_time = time.time()

            elif time.time() - self.start_time > self.allowed_time:
                self.alert_triggered = True

        else:
            self.start_time = None
            self.alert_triggered = False

        return self.alert_triggered