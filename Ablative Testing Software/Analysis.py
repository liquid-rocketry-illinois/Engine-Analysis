from pdb import runcall
import serial
import time as time
import numpy as np
import sympy as sp
import os

ser = serial.Serial('/dev/cu.usbmodem1101', 115200, timeout=1)
time.sleep(2)

filename = input('File Name: ') + '.csv'
path = os.path.join(os.getcwd(), filename)
isdata = False
run = True

while True:
    if ser.in_waiting > 0:
        # Read a line of data and decode from bytes to string
        line = ser.readline().decode('utf-8').rstrip()
        print(line)
        if line == "------------------------------":
            isdata = True
            break

while run: 
    if ser.in_waiting > 0:
        with open(filename, 'a') as f:
            line = ser.readline().decode('utf-8').rstrip()
            f.write(f"{line}\n")