import os
import json

def enumerate_folder(folder_path):
    info_list = []
    for folder_name, sub_folders, file_names in os.walk(folder_path):
        for file_name in file_names:
            if (file_name == "OpBasicInfo.csv"):
                info_list.append(os.path.join(folder_name, file_name))
    return info_list
            
 
folder_path = "./prof_output"
info_list = enumerate_folder(folder_path)
assert(len(info_list) == 5)
time_score = 0
for info in info_list:
    with open(info, 'r') as f:
        text = f.readlines()
        s = text[1]
        time_score += float(s.split(',')[2])

print("Your time score is " + str(time_score) + " us.")
out_time = 20000
try:
    os.remove("result.json")
except:
    pass
with open('result.json', 'w') as file:
    score_dict = {}
    # score_dict["score"] = (out_time - time_score) / out_time * 100
    # score_dict["score"] = max(score_dict["score"], 0.0)
    score_dict["score"] = time_score
    score_dict["key"] = "soft_capping"
    score_dict["time"] = time_score
    score_json = json.dumps(score_dict)
    print(score_json)
    file.write(str(score_json))
    