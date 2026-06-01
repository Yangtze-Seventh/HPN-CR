import sys
import os
from datetime import datetime

class Logger(object):
    def __init__(self, log_dir="log", stream=sys.stdout):
        # 创建log目录
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        # 以当前时间命名日志文件
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(log_dir, f"{now}.log")
        self.terminal = stream
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

if __name__ == "__main__":
    sys.stdout = Logger("log", sys.stdout)
    sys.stderr = Logger("log", sys.stderr)
    # print("终端输出会被记录到 log 目录下的时间戳日志文件中。")