import numpy as np
import torch

class Graph:
    def __init__(self, strategy='uniform'):
        self.get_edge()
        self.hop_dis = self.get_hop_distance(self.num_node, self.edge)
        self.get_adjacency(strategy)

    def get_edge(self):
        self.num_node = 55
        self_link = [(i, i) for i in range(self.num_node)]
        neighbor_link = []

        pose_edges = [
            (0, 1), (0, 2), (1, 3), (2, 4), 
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), 
            (5, 11), (6, 12), (11, 12) 
        ]
        neighbor_link.extend(pose_edges)

        hand_structure = [
            (0,1), (1,2), (2,3), (3,4),
            (0,5), (5,6), (6,7), (7,8),
            (0,9), (9,10), (10,11), (11,12),
            (0,13), (13,14), (14,15), (15,16),
            (0,17), (17,18), (18,19), (19,20)
        ]
        
        for i, j in hand_structure:
            neighbor_link.append((13+i, 13+j))
            
        for i, j in hand_structure:
            neighbor_link.append((34+i, 34+j))

        neighbor_link.append((9, 13))
        neighbor_link.append((10, 34))

        self.edge = self_link + neighbor_link
        self.center = 1 

    def get_hop_distance(self, num_node, edge, max_hop=1):
        A = np.zeros((num_node, num_node))
        for i, j in edge:
            A[j, i] = 1
            A[i, j] = 1
        return A

    def get_adjacency(self, strategy):
        valid_hop = range(0, 2)
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1
        normalize_adjacency = self.normalize_digraph(adjacency)
        
        A = np.zeros((1, self.num_node, self.num_node))
        A[0] = normalize_adjacency
        self.A = A

    def normalize_digraph(self, A):
        Dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i]**(-1)
        AD = np.dot(A, Dn)
        return AD