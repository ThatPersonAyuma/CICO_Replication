# This file contains Global Variables That will be used to callculate Exec Time of the Pipeline
# This is done this way to exclude time needed for open file, preprocessing, etc.

TOTAL_TIME :float= 0

def restart():
    TOTAL_TIME = 0
    
def add(time):
    global TOTAL_TIME
    TOTAL_TIME+=time
    
def get()->float:
    return TOTAL_TIME

