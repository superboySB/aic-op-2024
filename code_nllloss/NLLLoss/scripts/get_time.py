import csv  
from pathlib import Path  
import sys
import os
def list_files(directory):
    return [os.path.join(dp, f) for dp, dn, fn in os.walk(os.path.expanduser(directory)) for f in fn]

def get_time(file_path, time_use_list):
    with open(file_path, 'r', encoding='utf-8') as file:  
        reader = csv.DictReader(file)
        for row in reader:  
            time_use = row['Task Duration(us)']
            time_use_list.append(int(float(time_use)* 1000000))


def find_min_time(path):
    min_time = 0
    time_use_list = []
    Dir='./prof_output/'+path
    directory = Path(Dir)
    filename_pattern = '/OpBasicInfo.csv'

    file_list = list_files(Dir)
    build_path = ""
    for i in file_list:
        if filename_pattern in i:
            build_path = os.path.dirname(os.path.abspath(i))
            break
    build_path=(build_path+filename_pattern)
    get_time(build_path, time_use_list)
    
    
    if len(time_use_list) > 0:
        min_time = min(time_use_list) 

    print(min_time)

if __name__ == '__main__':
    find_min_time(sys.argv[1])
    


