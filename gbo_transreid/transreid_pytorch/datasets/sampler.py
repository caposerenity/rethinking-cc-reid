from torch.utils.data.sampler import Sampler
from collections import defaultdict
import copy
import torch
import random
import numpy as np

class RandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list) #dict with list value
        #{783: [0, 5, 116, 876, 1554, 2041],...,}
        #self.cloth_id_dic = defaultdict(list)
        for index, (path, _, pid, _, _) in enumerate(self.data_source):
            self.index_dic[pid].append(index)
        #    self.cloth_id_dic[pid].append(clothes_id)
        self.pids = list(self.index_dic.keys())
        
        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        #print('iter sampler!!!')
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)
        
        return iter(final_idxs)

    def __len__(self):
        return self.length

class RandomIdentityOriginalSampler(Sampler):
    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list) #dict with list value
        self.ori_path_index_dic = defaultdict(list) #记录每个pid下每个原图的所有idx 记录每件衣服的原图
        #{783: [0, 5, 116, 876, 1554, 2041],...,}
        #self.cloth_id_dic = defaultdict(list)
        for index, (path, cloth_id, pid, _, _) in enumerate(self.data_source):
            o_path = path.split('/')[-1]
            
            if o_path[0]!='w':
                self.ori_path_index_dic[cloth_id].append(index)
            
            if o_path[0]=='w' and o_path[4:7]!=o_path[14:17]:
              self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())
        
        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        #selected_idx = random.sample(self.ori_path_index_dic[pid], 1)[0]

        #print('iter sampler!!!')
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                cloth_id = self.data_source[idx][1]
                sample_ori_cloth = random.sample(self.ori_path_index_dic[cloth_id], 1)[0]
                batch_idxs.append(sample_ori_cloth)
                if len(batch_idxs) == self.num_instances*2:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []
        
        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)
        
        return iter(final_idxs)

    def __len__(self):
        return self.length


class RandomIdentityClothSampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K, each instance has different cloth.
    """
    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list) #dict with list value
        #{783: [0, 5, 116, 876, 1554, 2041],...,}
        self.cloth_id_dic = defaultdict(list)
        for index, (_, clothes_id, pid, _, _) in enumerate(self.data_source):
            self.index_dic[pid].append(index)
            self.cloth_id_dic[pid].append(clothes_id)
        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            clothes = copy.deepcopy(self.cloth_id_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            c = list(zip(idxs,clothes)) # 将a,b整体作为一个zip,每个元素一一对应后打乱
            random.shuffle(c)
            idxs[:],clothes[:] = zip(*c)

            pid_cloth_sort = defaultdict(list)#pid内根据cloth分类
            for i in range(len(idxs)):
                pid_cloth_sort[clothes[i]].append(idxs[i])
            pid_cloth_sort = list(pid_cloth_sort.values())

            #for i in range(min(len(arr) for arr in pid_cloth_sort)):
            cursors = []
            for i in range(len(pid_cloth_sort)):
                cursors.append(0)
            while len(pid_cloth_sort)>=self.num_instances:
                shuffle_order = list(np.arange( len(pid_cloth_sort) ))
                random.shuffle(shuffle_order)
                batch_idxs = []
                cloth_to_del = []
                for k in shuffle_order[:self.num_instances]:
                    batch_idxs.append(pid_cloth_sort[k][ cursors[k] ])
                    cursors[k]+=1
                    if cursors[k]==len(pid_cloth_sort[k]):
                        cloth_to_del.append(k)
                for k in sorted(cloth_to_del, reverse=True):
                    del pid_cloth_sort[k]
                    del cursors[k]
                batch_idxs_dict[pid].append(batch_idxs)

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length    

class RandomIdentitySCSampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K, each instance has different cloth.
    """
    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list) #dict with list value
        #{783: [0, 5, 116, 876, 1554, 2041],...,}
        self.cloth_id_dic = defaultdict(list)
        for index, (_, clothes_id, pid, _, _) in enumerate(self.data_source):
            self.index_dic[pid].append(index)
            self.cloth_id_dic[pid].append(clothes_id)
        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            clothes = copy.deepcopy(self.cloth_id_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            c = list(zip(idxs,clothes)) # 将a,b整体作为一个zip,每个元素一一对应后打乱
            random.shuffle(c)
            idxs[:],clothes[:] = zip(*c)

            pid_cloth_sort = defaultdict(list)#pid内根据cloth分类
            for i in range(len(idxs)):
                pid_cloth_sort[clothes[i]].append(idxs[i])
            pid_cloth_sort = list(pid_cloth_sort.values())

            for cloth_instances in pid_cloth_sort:
                if len(cloth_instances)<self.num_instances:
                    continue
                for k in range(0, len(cloth_instances)-self.num_instances+1, self.num_instances):
                    batch_idxs = cloth_instances[k:k+self.num_instances]
                    if len(batch_idxs)==self.num_instances:
                        batch_idxs_dict[pid].append(batch_idxs)

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length   
