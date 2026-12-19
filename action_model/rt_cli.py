"""The robot's controls for the agent (the LLM). Each command prints the robot's page: what it knows, in words and
numbers.
  python rt_cli.py EPDIR start                    the task and the first page
  python rt_cli.py EPDIR go "SUB-GOALS"            set sub-goals; returns when they are done or something needs you
  python rt_cli.py EPDIR wait                       wait for the current sub-goals without changing them
  python rt_cli.py EPDIR page                      the page now, without changing anything
  python rt_cli.py EPDIR look                      save the camera picture (only if the page is not enough)
  python rt_cli.py EPDIR done                      the task is complete"""
import os
import sys
from multiprocessing.connection import Client


def main():
    ep, cmd = sys.argv[1], sys.argv[2]
    port = int(open(os.path.join(ep, "port")).read())
    req = {"cmd": cmd}
    if cmd == "go":
        req["text"] = " ".join(sys.argv[3:])
    c = Client(("127.0.0.1", port), authkey=b"vrt-rt")
    c.send(req)
    print(c.recv()["text"])
    c.close()


if __name__ == "__main__":
    main()
