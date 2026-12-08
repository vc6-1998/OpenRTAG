import argparse
import os
import shutil
import joblib
import re

import numpy as np
import torch
import tqdm
from torch import nn
import torch.nn.utils.rnn as rnn_utils
from torch.utils.data import DataLoader
import torch.utils.data as data_
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from functools import partial
import random
import transformers
from transformers import AutoTokenizer, LlamaForCausalLM, AutoModelForCausalLM
from utils.llm.prompt_utils import get_prompt_template
from utils.path import REPO_ROOT
from utils.credentials import require_api_key
from openai import OpenAI

def save_lm_head(model):
    lm_head_path = str(REPO_ROOT / "pretrain_models" / "head")
    if os.path.exists(lm_head_path):
        shutil.rmtree(lm_head_path, True)    
    os.makedirs(lm_head_path)
    joblib.dump(model.lm_head.to('cpu'), open(os.path.join(lm_head_path, 'lm_head.pkl'), 'wb'))

class RawTextData(data_.Dataset):
    def __init__(self, text, node_id):
        self.text = text
        self.node_id = node_id
    def __len__(self):
        return len(self.text)
    def __getitem__(self, idx):
        return (self.text[idx],self.node_id[idx])
    
def pretrain_collate_fn(data_tuple, tokenizer):   
    
    seq = [torch.tensor(sq[0]) for sq in data_tuple]
    node_id = [sq[1] for sq in data_tuple]
    seq = pad_sequence(seq, batch_first=True, padding_value=tokenizer.pad_token_id)   
    node_id = torch.tensor(node_id).view(-1,1)
    node_id = node_id.repeat(1,seq.shape[1])
    return seq, node_id

def get_text_embedding(model, tokenizer, x_text, device,args=None):
    feature_ls=[]
    print(len(list(x_text)))
    for text in list(x_text):
        # print(text)
        feature_ls.append(text)
    feature_ls_ids = []
    for f in feature_ls:
        feature_ls_ids.append(tokenizer(f, padding=True, truncation=True)['input_ids'])
    nodedata_ = RawTextData(feature_ls_ids, list(range(len(feature_ls))))
    node_data_loader = DataLoader(nodedata_, batch_size=args.llm_batch_size, shuffle=False, collate_fn=partial(pretrain_collate_fn, tokenizer=tokenizer))
    text_embeddings_ls = []
    embedding_dim=model.config.hidden_size
    for i in range(1):
        for (text, node_id) in tqdm.tqdm(node_data_loader):
            with torch.no_grad():
                text_id, labels = text[:,:], text[:, :]
                
                attention_mask = (text_id != tokenizer.pad_token_id).long()
                text_id = text_id.to(device)
                attention_mask = attention_mask.to(device)
                embeddings = model.model(input_ids=text_id, attention_mask=attention_mask)[0]
                labels = labels[..., 1:].long()
                
                text_last_position = attention_mask.sum(dim=1)-1
                
                text_embedding = embeddings.gather(1, text_last_position.view(-1,1,1).repeat(1,1,embedding_dim)).view(-1,embedding_dim)
                text_embeddings_ls.append(text_embedding.to('cpu'))
    text_embedding = torch.cat(text_embeddings_ls, dim=0)
    text_embedding = text_embedding.numpy()
    return text_embedding

def get_edgeprompt_embedding(model, tokenizer, x_text, edge_index, template_l, template_m, device, args=None):
    feature_ls=[]
    for text in list(x_text):
        feature_ls.append(text)
    feature_ls_ids = []
    for edge in edge_index:
        feature_ls_ids.append(tokenizer(template_l + feature_ls[edge[0]] + template_m + feature_ls[edge[1]], 
                                padding=True, truncation=True)['input_ids'])
    # for f in feature_ls:
    #     feature_ls_ids.append(tokenizer(template_l + f + template_r, padding=True, truncation=True)['input_ids'])
    nodedata_ = RawTextData(feature_ls_ids, list(range(edge_index.size(0))))
    node_data_loader = DataLoader(nodedata_, batch_size = args.llm_batch_size, shuffle = False, collate_fn=partial(pretrain_collate_fn, tokenizer=tokenizer))
    prompt_embeddings_ls = []
    embedding_dim = model.config.hidden_size
    for i in range(1):
        for (text, node_id) in tqdm.tqdm(node_data_loader):
            with torch.no_grad():
                text_id, labels = text[:,:], text[:, :]
                
                attention_mask = (text_id != tokenizer.pad_token_id).long()
                text_id = text_id.to(device)
                attention_mask = attention_mask.to(device)
                embeddings = model.model(input_ids=text_id, attention_mask=attention_mask)[0]
                labels = labels[..., 1:].long()
                
                prompt_last_position = attention_mask.sum(dim=1)-1
                
                prompt_embedding = embeddings.gather(1, prompt_last_position.view(-1,1,1).repeat(1,1,embedding_dim)).view(-1,embedding_dim)
                prompt_embeddings_ls.append(prompt_embedding.to('cpu'))
    prompt_embedding = torch.cat(prompt_embeddings_ls, dim=0)
    return prompt_embedding

def get_nodeprompt_embedding(model, tokenizer, x_text, data_name, device, args=None):
    feature_ls=[]
    template_l, template_r = get_prompt_template(data_name, 'node')
    print(len(list(x_text)))
    for text in list(x_text):
        feature_ls.append(text)
    feature_ls_ids = []
    for f in feature_ls:
        feature_ls_ids.append(tokenizer(template_l + f + template_r, padding=True, truncation=True)['input_ids'])
    nodedata_ = RawTextData(feature_ls_ids, list(range(len(feature_ls))))
    node_data_loader = DataLoader(nodedata_, batch_size = args.llm_batch_size, shuffle = False, collate_fn=partial(pretrain_collate_fn, tokenizer=tokenizer))
    prompt_embeddings_ls = []
    embedding_dim = model.config.hidden_size
    for i in range(1):
        for (text, node_id) in tqdm.tqdm(node_data_loader):
            with torch.no_grad():
                text_id, labels = text[:,:], text[:, :]
                
                attention_mask = (text_id != tokenizer.pad_token_id).long()
                text_id = text_id.to(device)
                attention_mask = attention_mask.to(device)
                embeddings = model.model(input_ids=text_id, attention_mask=attention_mask)[0]
                labels = labels[..., 1:].long()
                
                prompt_last_position = attention_mask.sum(dim=1)-1
                
                prompt_embedding = embeddings.gather(1, prompt_last_position.view(-1,1,1).repeat(1,1,embedding_dim)).view(-1,embedding_dim)
                prompt_embeddings_ls.append(prompt_embedding.to('cpu'))
    prompt_embedding = torch.cat(prompt_embeddings_ls, dim=0)
    return prompt_embedding

def get_simchoose(model, tokenizer, x_text, data_name, device, nei_text):
    template_l, template_r = get_prompt_template(data_name, "simchoose")
    query = template_l + f"###The abstract of this paper is: {x_text}\n" + "###The abstract of relavant papers are: \n"
    for i, text in enumerate(nei_text):
        query += f"Related paper {i}: {text}\n"
    query += template_r
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": query}],
                                       add_generation_prompt=True,
                                       tokenize=True,
                                       return_tensors="pt",
                                       return_dict=True
                                       )
    inputs = inputs.to(device)
    
    gen_kwargs = {"max_length": 8000, "do_sample": True, "top_p": 0.98, "temperature": 0.7, "repetition_penalty": 1.0}
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.split('\n')[1]
        answer = re.findall(r'\d+', answer)[0]
        answer = int(answer)
        # answer = re.findall(r'-(\d+)', answer)
    # print(answer)
    return answer

def get_simscore(model, tokenizer, x_text, data_name, device, nei_text):
    template_l, template_r = get_prompt_template(data_name, "simscore")
    query = template_l + f"###The abstract of paper A is: {x_text}\n" + "###The abstract of relavant papers are: \n"
    for i, text in enumerate(nei_text):
        query += f"Relavant paper {i}: {text}\n"
    query += template_r
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": query}],
                                       add_generation_prompt=True,
                                       tokenize=True,
                                       return_tensors="pt",
                                       return_dict=True
                                       )
    inputs = inputs.to(device)
    
    gen_kwargs = {"max_length": 8000, "do_sample": True, "top_p": 0.98, "temperature": 0.7, "repetition_penalty": 1.0}
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer_list = re.findall(r'-(\d+)', answer)
        answer_list = [int(i) for i in answer_list]
    # print(answer)
    return answer_list

def get_nodescore2(model, tokenizer, x_text, data_name, device):
    template_l, template_r = get_prompt_template(data_name, "classscore2")
    query = template_l + f"###The abstract of the paper is: {x_text}\n" 
    query += template_r
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": query}],
                                       add_generation_prompt=True,
                                       tokenize=True,
                                       return_tensors="pt",
                                       return_dict=True
                                       )
    inputs = inputs.to(device)
    
    gen_kwargs = {"max_length": 4500, "do_sample": True, "top_p": 0.95, "temperature": 0.3, "repetition_penalty": 1.0}
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = re.findall(r'-(\d+)', answer)
        answer = [int(i) for i in answer]
    # print(answer)
    return answer

def get_nodescore_api(llm_name, fall_back_llms, x_text, data_name, nei_text=None):
    template_l, template_r = get_prompt_template(data_name, "classscore")
    if data_name in ['cora', 'citeseer', 'pubmed']:
        query = template_l + f"###The abstract of paper A is: {x_text}\n" + "###The abstract of relavant papers are: \n" 
    elif data_name == 'instagram':
        query = template_l + f"###The personal profile of user A is: {x_text}\n" + "###The personal profile of relavant users are: \n"
    elif data_name == 'reddit':
        query = template_l + f"###The last 3 posts of user A is: {x_text}\n" + "###The last 3 psots of relavant users are: \n"
    elif data_name == 'wikics':
        query = template_l + f"###The content of webpage A is: {x_text}\n" + "###The content of relavant webpages are: \n"
    elif data_name == 'history' or data_name == 'children':
        query = template_l + f"###The description and title of book A is: {x_text}\n" + "###The description and title of relavant books are: \n"
    elif data_name == 'photo':
        query = template_l + f"###The user review of electronic product A is: {x_text}\n" + "###The description and title of relavant electronic products are: \n"
    elif data_name == 'amazonratings':
        query = template_l + f"###The description of product A is: {x_text}\n" + "###The description of relavant products are: \n"
        
    for text in nei_text:
        query += text + "\n"
        
    query += template_r
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=require_api_key("OPENROUTER_API_KEY"),
    )
    try:
        completion = client.chat.completions.create(
            model=llm_name,
            messages=[
                {
                "role": "user",
                "content": query
                }
            ],
            extra_body={
                "models": fall_back_llms
            }
        )
        answer = completion.choices[0].message.content
        # print(f"{actual_model_used} answer:\\n {answer}")
    except Exception as e:
        print(f"OpenRouter API infer error: {str(e)}")
    answer = re.findall(r'-(\d+)', answer)
    answer = [int(i) for i in answer]
    # print(answer)
    return answer

def get_nodescore(model, tokenizer, x_text, data_name, device, nei_text=None):
    template_l, template_r = get_prompt_template(data_name, "classscore")
    if data_name in ['cora', 'citeseer', 'pubmed']:
        query = template_l + f"###The abstract of paper A is: {x_text}\n" + "###The abstract of relavant papers are: \n" 
    elif data_name == 'instagram':
        query = template_l + f"###The personal profile of user A is: {x_text}\n" + "###The personal profile of relavant users are: \n"
    elif data_name == 'reddit':
        query = template_l + f"###The last 3 posts of user A is: {x_text}\n" + "###The last 3 psots of relavant users are: \n"
    elif data_name == 'wikics':
        query = template_l + f"###The content of webpage A is: {x_text}\n" + "###The content of relavant webpages are: \n"
    elif data_name == 'history' or data_name == 'children':
        query = template_l + f"###The description and title of book A is: {x_text}\n" + "###The description and title of relavant books are: \n"
    elif data_name == 'photo':
        query = template_l + f"###The user review of electronic product A is: {x_text}\n" + "###The description and title of relavant electronic products are: \n"
    elif data_name == 'amazonratings':
        query = template_l + f"###The description of product A is: {x_text}\n" + "###The description of relavant products are: \n"
        
    for text in nei_text:
        query += text + "\n"
        
    query += template_r
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": query}],
                                       add_generation_prompt=True,
                                       tokenize=True,
                                       truncation=True,
                                       max_length=8000,
                                       return_tensors="pt",
                                       return_dict=True
                                       )
    inputs = inputs.to(device)
    
    gen_kwargs = {"max_length": 9000, "do_sample": True, "top_p": 0.98, "temperature": 0.3, "repetition_penalty": 1.0}
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = re.findall(r'-(\d+)', answer)
        answer = [int(i) for i in answer]
    # print(answer)
    return answer

def get_nodeprompt_community1(model, tokenizer, x_text, data_name, device, group):
    # print(len(list(x_text)))
    template_l, template_r = get_prompt_template(data_name, "community1")
    question = template_l
    for i, node in enumerate(group):
        question += f'paper {i + 1}: ' + x_text[node] + '\n'
    question += template_r
    with torch.no_grad():
        inputs = tokenizer(question, return_tensors="pt").to(device)
        input_ids = tokenizer.encode(question, return_tensors="pt")
        attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)
        generate_ids = model.generate(inputs.input_ids, max_new_tokens=150, attention_mask=attention_mask, pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        # print(answer.split("Answer:")[-1])
        # answer = re.findall(r'\d+', answer.split("Answer:")[-1].split('.')[0])       
        answer = answer.split("Answer:")[-1].split('.')[0]
        # print(answer)
    return answer

def get_nodeprompt_pair(model, tokenizer, x_text, data_name, device, node1, node2):
    # print(len(list(x_text)))
    template_l, template_r = get_prompt_template(data_name, "pairpredict")
    question = template_l
    question += f'The abstract of paper 1: {x_text[node1]}\n'
    question += f'The abstract of paper 2: {x_text[node2]}\n'
    question += template_r
    with torch.no_grad():
        inputs = tokenizer(question, return_tensors="pt").to(device)
        input_ids = tokenizer.encode(question, return_tensors="pt")
        attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)
        generate_ids = model.generate(inputs.input_ids, max_new_tokens=50, attention_mask=attention_mask, pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        answer = answer.split("Answer:")[-1]
     
    return answer

def get_groupchoose(model, tokenizer, x_text, data_name, device, group):
    template_l, template_m, template_r = get_prompt_template(data_name, 'correlationrank')
    question = template_l
    central_node = group[:-1]
    choose_node = group[-1]
    for i, node in enumerate(central_node):
        question += f"The abstract of representative paper {i}: {x_text[node]}\n"
    question += template_m + x_text[choose_node] + '\n' + template_r
    with torch.no_grad():
        inputs = tokenizer(question, return_tensors="pt").to(device)
        input_ids = tokenizer.encode(question, return_tensors="pt")
        attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)
        generate_ids = model.generate(inputs.input_ids, max_new_tokens=512, attention_mask=attention_mask, pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        answer = answer.split("Answer:")[-1]
        matches = re.findall(r'\d+', answer)
        numbers = list(map(int, matches))
    return numbers

def get_nodeprompt_subdivide(model, tokenizer, x_text, data_name, device, group):
    # print(len(list(x_text)))
    template_l, template_r = get_prompt_template(data_name, "subdivide-2")
    group_num = len(group)
    count_list = [x for x in range(group_num)]
    question = template_l
    for i, node in enumerate(group):
        question += f'The abstract of paper {i}: ' + x_text[i] + '\n'
    question += template_r
    subgroups = []
    with torch.no_grad():
        inputs = tokenizer(question, return_tensors="pt").to(device)
        input_ids = tokenizer.encode(question, return_tensors="pt")
        attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)
        generate_ids = model.generate(inputs.input_ids, max_new_tokens=512, attention_mask=attention_mask, pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        answer = answer.split("Answer:")[-1]
    #     groups_out = re.findall(r'Group \d+: \((.*?)\)', answer)
    #     groups_out = list(set(groups_out))
    #     for group_out in groups_out:
    #         subgroup_id = re.findall(r'\d+', group_out)
    #         # subgroups.append(subgroup)
    #         subgroup = []
    #         for i in subgroup_id:
    #             i = int(i)
    #             if i in count_list:
    #                 count_list.remove(i)
    #                 subgroup.append(group[i])
    #         subgroups.append(subgroup)
    #     if len(count_list) == 1:
    #         subgroup = [group[i] for i in count_list]
    #         subgroups[-1] += subgroup
    #     elif len(count_list) > 1:
    #         subgroup = [group[i] for i in count_list]
    #         subgroups.append(subgroup)
    #     subgroups = [subgroup for subgroup in subgroups if subgroup]
     
    # return subgroups
    return answer

def get_nodeprompt_groupclassify(model, tokenizer, x_text, data_name, device, group):
    # print(len(list(x_text)))
    template_l, template_r = get_prompt_template(data_name, "groupclassify")
    question = template_l
    for i, node in enumerate(group):
        question += f'paper {i}: ' + x_text[node] + '\n'
    question += template_r
    with torch.no_grad():
        inputs = tokenizer(question, return_tensors="pt").to(device)
        input_ids = tokenizer.encode(question, return_tensors="pt")
        attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)
        generate_ids = model.generate(inputs.input_ids, max_new_tokens=200, attention_mask=attention_mask, pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        answer = answer.split("Answer:")[-1]
        # print(answer)
        category = re.findall(r'\((.*?)\)', answer)
        # print(category)
    return category

def get_nodeprompt_compress(model, tokenizer, x_text, data_name, device):
    # print(len(list(x_text)))
    answer_list = []
    template_l, template_r = get_prompt_template(data_name, "compress")
    for text in tqdm.tqdm(x_text):
        question = template_l + text + template_r
        with torch.no_grad():
            inputs = tokenizer(question, return_tensors="pt").to(device)
            input_ids = tokenizer.encode(question, return_tensors="pt")
            attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)
            generate_ids = model.generate(inputs.input_ids, max_new_tokens=100, attention_mask=attention_mask, pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
            answer = answer.split("Answer:")[-1]
            # print(answer)
        answer_list.append(answer)
    return answer_list

def get_text_similarity(model, tokenizer, x_text, data_name, device, example=None):
    template_l, template_m, template_r = get_prompt_template(data_name, "similarity")
    query = template_l + example + template_m
    central_node_text = x_text[:-1]
    regular_node_text = x_text[-1]
    for i, text in enumerate(central_node_text):
        query += f"The abstract of the representative paper {i}: {text}\n"
    query += f"The abstract of the regular paper: {regular_node_text}\n"
    query += template_r

    inputs = tokenizer.apply_chat_template([{"role": "user", "content": query}],
                                       add_generation_prompt=True,
                                       tokenize=True,
                                       return_tensors="pt",
                                       return_dict=True
                                       )
    inputs = inputs.to(device)
    
    gen_kwargs = {"max_length": 9500, "do_sample": True, "top_p": 0.98, "temperature": 0.3, "repetition_penalty": 1.0}
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.split("\n")[1]
        matches = re.findall(r'\d+', answer)
        numbers = list(map(int, matches))
    # print(answer)
    return numbers

def get_text_edgepredict(model, tokenizer, node1_text, node2_text, data_name, device):
    template_l, template_r = get_prompt_template(data_name, 'edge')
    text = template_l
    text += f"The title and abstract of the first paper: {node1_text}\n"
    text += f"The title and abstract of the second paper: {node2_text}\n"
    text += template_r
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                            add_generation_prompt=True,
                                            tokenize=True,
                                            return_tensors="pt",
                                            return_dict=True
                                            )
    inputs = inputs.to(device)

    gen_kwargs = {"max_length": 4500, "do_sample": True, "top_p": 0.98, "temperature": 0.3, "repetition_penalty": 1.0}
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.split('\n')[1]
        answer = answer.split(',')[0]
    return answer

def get_text_noderelevance(model, tokenizer, node1_text, node2_text, data_name, device):
    template_l = get_prompt_template(data_name, 'edge2')
    text = template_l
    text += f"The title and abstract of the first paper: \n{node1_text}\n"
    text += f"The title and abstract of the second paper: \n{node2_text}\n"
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                            add_generation_prompt=True,
                                            tokenize=True,
                                            return_tensors="pt",
                                            return_dict=True
                                            )
    inputs = inputs.to(device)

    gen_kwargs = {"max_length": 4000, "do_sample": True, "top_p": 0.98, "temperature": 0.3, "repetition_penalty": 1.0}
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        match = re.search(r'"Relevance Score": (\d+)', answer)
        relevance_score = int(match.group(1))
        index_start = answer.find('{')
        index_end = answer.find('}')
        if index_start != -1 and index_end != -1:
            answer = answer[index_start:index_end+1]
    return text + "Answer:\n" + answer, relevance_score
    # return answer, relevance_score

def lm_encode_text(model, tokenizer, text, device):
    # template_l, template_r = get_prompt_template('citeseer', 'node')
    # text = template_l + "The abstract of this paper is: \n" + text
    inputs = tokenizer(text, max_length=512, padding="max_length", truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    # 获取[CLS] token的输出作为句子表示
    # embedding = torch.mean(outputs.last_hidden_state, dim=1)
    # embedding, _ = torch.max(outputs.last_hidden_state, dim=1)
    embedding = outputs.last_hidden_state[:, 0, :]
    embedding = np.squeeze(embedding.cpu().detach().numpy())
    return embedding

def llm_encode_text(model, tokenizer, text, device):
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        
    hidden_states = outputs.hidden_states
    last_hidden_state = hidden_states[-1]
    embedding = last_hidden_state.mean(dim=1) 
    # embedding = last_hidden_state[:, 0, :]
    embedding = embedding.to(torch.float32)
    
    embedding = np.squeeze(embedding.cpu().detach().numpy())
    return embedding

# def llmprocess(args, device, embedding_type, class_dict=None, edge_index=None, group=None):

#     model = LlamaForCausalLM.from_pretrained(args.llm_path).to(device)
#     tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
#     tokenizer.pad_token='[PAD]' # for batch preprocess

#     # save_lm_head(model)

#     x_text = np.load(f'./datasets/{args.data_name}/raw/x_text.npy')
#     if embedding_type == "text":
#         # template_l, template_r = get_template_by_dataset(args.data_name)
#         h = get_text_embedding(model, tokenizer, x_text, device, args)
#         np.save(f'{save_path}/{args.data_name}_h.npy', h)
#         # print(h.shape)
#         # print(h)
#     elif embedding_type == "edgeprompt":
#         save_path = f'./data/{args.data_name}/processed'
#         template_l, template_m = get_prompt_template(args.data_name, "edge")
#         h = get_edgeprompt_embedding(model, tokenizer, x_text, edge_index, template_l, template_m, device, args)
#         return h.float()
#     elif embedding_type == "nodeprompt":
#         save_path = f'./datasets/{args.data_name}/processed'
#         h = get_nodeprompt_embedding(model, tokenizer, x_text, args.data_name, device, args)
#         np.save(f'{save_path}/nodeprompt_h', h)
#     elif embedding_type == "answer":
#         template_l, template_r = get_prompt_template(args.data_name, "node")
#         get_nodeprompt_answer(model, tokenizer, x_text, template_l, template_r, device, class_dict, args)
#     elif embedding_type == "community":
#         get_nodeprompt_community1(model, tokenizer, x_text, args.data_name, device, group)
#     elif embedding_type == "compress":
#         cps_text = get_nodeprompt_compress(model, tokenizer, x_text, args.data_name, device)
#         np.save(f'{save_path}/brief_text', cps_text)
#     elif embedding_type == "exp":
#         prompt = "Here is an article about mechine learning. The title and the abstract of the paper are: \
#                 Exploration versus Exploitation in Topic Driven Crawlers Topic driven crawlers are increasingly seen as a way to address the scalability limitations of universal search engines, by distributing the crawling process across users, queries, or even client computers. The context available to a topic driven crawler allows for informed decisions about how to prioritize the links to be explored, given time and bandwidth constraints. We have developed a framework and a number of methods to evaluate the performance of topic driven crawler algorithms in a fair way, under limited memory resources. Quality metrics are derived from lexical features, link analysis, and a hybrid combination of the two. In this paper we focus on the issue of how greedy a crawler should be. Given noisy quality estimates of links in a frontier, we investigate what is an appropriate balance between a crawler's need to exploit this information to focus on the most promising links, and the need to explore links that appear suboptimal but might lead to more relevant pages. We show that exploration is essential to locate the most relevant pages under a number of quality measures, in spite of a penalty in the early stage of the crawl.\
#                 This article belongs to one of the following categories: Agents, Artificial intelligence, Database, Information retrieval, Mechine learning, Human-Computer Interaction. Based on the title and abstract about the paper, which category does this article belong to? Please answer me in one phrase."
#         inputs = tokenizer(prompt, return_tensors="pt").to(device)
#         generate_ids = model.generate(inputs.input_ids, max_new_tokens=20)
#         print(tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0])

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser('preprocess text-attributed graph by LLMs to gain the token embedding')
#     parser.add_argument('--data_name', type=str, help='dataset to be used', default='cora',
#                         choices=['arxiv', 'instagram', 'reddit'])
#     parser.add_argument('--batch_size', type=int, default=2, help='batch size of llama 2')
#     parser.add_argument('--plm_path', type=str, default='../../LLM/ydyajyA/Llama-2-13b-hf', help='path of llama 2')
#     parser.add_argument('--gpu', type=int, default=0, help='number of gpu to use')
#     parser.add_argument('--pretrain_save_path', type=str, default='./token_embedding/', help='path of saving pretrain data')
#     parser.add_argument('--prompt_save_path', type=str, default='./prompt_embedding/', help='path of saving prompt embedding')
#     parser.add_argument('--type',type=str,default='pretrain',help='preprocess type', choices = ['pretrain','prompt','all','convert'])
#     args = parser.parse_args()
    
#     args.device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu'
#     device = args.device
#     llmprocess(args, device)
