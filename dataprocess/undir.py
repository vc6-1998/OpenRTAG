import os.path as osp
import pickle as pkl
import numpy as np
import torch
import networkx as nx

from dataprocess.base_data import Graph, Edge
from dataprocess.base_dataset import NodeDataset
from dataprocess.raw_text import load_raw_texts
from dataprocess.utils import load_edge_index, load_feature_matrix, stratified_data_split
from utils.path import atomic_output

class UnDirDataset(NodeDataset):

    def __init__(self, name, root, k, need_graph=True):
        super(UnDirDataset, self).__init__(root, name, k)
        self.read_file()
        self.h = None
        # Load text
        self.texts = load_raw_texts(self.raw_dir)
        if self.texts.ndim == 0 or self.texts.shape[0] != self.num_node:
            raise ValueError(f"{self.raw_dir}: expected one text entry for each of {self.num_node} nodes")
        if need_graph:
            self.graph = nx.from_scipy_sparse_array(self.adj)
        self.keep_nodes = torch.tensor([i for i in range(self.num_node)], dtype=torch.int)

        # Data split (train, val, test)
        if self.name == "cora":
            self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)

            # self.train_idx = np.load(osp.join(self.raw_dir, 'train_idx.npy'))
            # self.val_idx = np.load(osp.join(self.raw_dir, 'val_idx.npy'))
            # self.test_idx = np.load(osp.join(self.raw_dir, 'test_idx.npy'))

            self.class_name = [
                'Case Based', 'Genetic Algorithms', 'Neural Networks',
                'Probabilistic Methods', 'Reinforcement Learning',
                'Rule Learning', 'Theory'
            ]
        elif self.name == "citeseer":
            self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)

            # self.train_idx = np.load(osp.join(self.raw_dir, 'train_idx.npy'))
            # self.val_idx = np.load(osp.join(self.raw_dir, 'val_idx.npy'))
            # self.test_idx = np.load(osp.join(self.raw_dir, 'test_idx.npy'))

            self.class_name = [
                'Agents', 'Machine Learning', 'Information Retrieval',
                'Database', 'Human-computer Interaction',
                'Artificial Intelligence'
            ]
        elif self.name == 'pubmed':
            self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)
            # self.train_idx = np.load(osp.join(self.raw_dir, 'train_idx.npy'))
            # self.val_idx = np.load(osp.join(self.raw_dir, 'val_idx.npy'))
            # self.test_idx = np.load(osp.join(self.raw_dir, 'test_idx.npy'))

            self.class_name = [
                'Diabetes Mellitus Experimental', 'Diabetes Mellitus Type 1',
                'Diabetes Mellitus Type 2'
            ]
        elif self.name == 'history':
            self.train_idx, self.val_idx, self.test_idx = stratified_data_split(self.y.numpy(), 0.6, 0.2, 0.2)
            # self.train_idx = np.load(osp.join(self.raw_dir, 'train_idx.npy'))
            # self.val_idx = np.load(osp.join(self.raw_dir, 'val_idx.npy'))
            # self.test_idx = np.load(osp.join(self.raw_dir, 'test_idx.npy'))
            self.class_name = [
                'World', 'Americas', 'Asia', 'Military', 'Europe', 'Russia',
                'Africa', 'Ancient Civilizations', 'Middle East',
                'Historical Study & Educational Resources',
                'Australia & Oceania', 'Arctic & Antarctica'
            ]

        elif self.name == 'photo':
            self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)
            # self.train_idx = np.load(osp.join(self.raw_dir, 'train_idx.npy'))
            # self.val_idx = np.load(osp.join(self.raw_dir, 'val_idx.npy'))
            # self.test_idx = np.load(osp.join(self.raw_dir, 'test_idx.npy'))
            self.class_name = [
                'Film Photography', 'Video', 'Digital Cameras', 'Accessories',
                'Binoculars & Scopes', 'Lenses', 'Bags & Cases',
                'Lighting & Studio', 'Flashes', 'Tripods & Monopods',
                'Underwater Photography', 'Video Surveillance'
            ]

            self.class_description = [
                "Film Photography: Rediscover traditional film photography with a variety of cameras, film stocks, and darkroom equipment for a vintage aesthetic.",
                "Video: Elevate your videography with professional equipment, including camcorders, drones, gimbals, and editing software.",
                "Digital Cameras: Upgrade to advanced digital cameras, including DSLRs, mirrorless models, and bundles for high-quality photography.",
                "Accessories: Enhance your photography with essential accessories like memory cards, batteries, grips, and remote controls.",
                "Binoculars & Scopes: Focus on distant subjects with high-quality binoculars and scopes for birdwatching, nature observation, and stargazing.",
                "Lenses: Expand creative possibilities with a wide range of camera lenses, from wide-angle to telephoto and prime to zoom.",
                "Bags & Cases: Protect your gear with durable and stylish bags and cases, including backpacks, messenger bags, and roller cases.",
                "Lighting & Studio: Achieve perfect illumination and creative effects with professional lighting and studio equipment.",
                "Flashes: Illuminate subjects with precision using high-performance camera flashes, from compact to powerful studio strobes.",
                "Tripods & Monopods: Capture steady, blur-free shots with sturdy tripods and monopods for both photography and videography.",
                "Underwater Photography: Explore underwater photography with waterproof cameras, housings, and accessories for stunning marine life shots.",
                "Video Surveillance: Improve security with advanced video surveillance systems, including IP cameras, recorders, and monitoring software."
            ]

            self.class_emb = torch.tensor(
                np.load(osp.join(self.raw_dir, "class_emb.npy")),
                dtype=torch.float,
            )

        elif self.name == 'children':
            self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)
            # self.train_idx = np.load(osp.join(self.raw_dir, 'train_idx.npy'))
            # self.val_idx = np.load(osp.join(self.raw_dir, 'val_idx.npy'))
            # self.test_idx = np.load(osp.join(self.raw_dir, 'test_idx.npy'))
            self.class_name = [
                'Literature & Fiction', 'Animals',
                'Growing Up & Facts of Life', 'Fairy Tales Folk Tales & Myths',
                'Activities Crafts & Games', 'Action & Adventure',
                'Geography & Cultures', 'Education & Reference',
                'Arts Music & Photography', 'Holidays & Celebrations',
                'Science Nature & How It Works', 'Biographies'
            ]

        elif self.name == 'amazonratings':
            self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)
            # self.train_idx = np.load(osp.join(self.raw_dir, 'train_idx.npy'))
            # self.val_idx = np.load(osp.join(self.raw_dir, 'val_idx.npy'))
            # self.test_idx = np.load(osp.join(self.raw_dir, 'test_idx.npy'))
            self.class_name = [
                '5 score', '4.5 score', '4 score', '3.5 score', '0-3 score'
            ]

        elif self.name in ['instagram', 'reddit']:
            self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)
            # self.train_idx = np.load(osp.join(self.raw_dir, 'train_idx.npy'))
            # self.val_idx = np.load(osp.join(self.raw_dir, 'val_idx.npy'))
            # self.test_idx = np.load(osp.join(self.raw_dir, 'test_idx.npy'))

            if self.name == 'instagram':
                self.class_name = ['Commercial User', 'Normal User']
            elif self.name == 'reddit':
                self.class_name = ['Popular User', 'Unpopular User']
        elif self.name == 'wikics':
            self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)
            # self.train_idx = np.load(osp.join(self.raw_dir, 'train_idx.npy'))
            # self.val_idx = np.load(osp.join(self.raw_dir, 'val_idx.npy'))
            # self.test_idx = np.load(osp.join(self.raw_dir, 'test_idx.npy'))
            self.class_name = [
                'Computational Linguistics', 'Databases', 'Operating Systems',
                'Computer Architecture', 'Computer Security',
                'Internet Protocols', 'Computer File Systems',
                'DistributComputing Architecture', 'Web Technology',
                'Programming Language Topics'
            ]

            self.class_description = [
                "Computational Linguistics: The study of using computational methods to analyze, understand, and generate natural language.",
                "Databases: Focuses on the organization, storage, retrieval, and management of data.",
                "Operating Systems: Explores the principles of design, resource management, and process scheduling in operating systems.",
                "Computer Architecture: Examines the structure of computer hardware and its impact on performance and efficiency.",
                "Computer Security: Involves mechanisms and techniques to protect information systems and ensure privacy.",
                "Internet Protocols: Covers the rules and standards for communication across computer networks, such as TCP/IP.",
                "Computer File Systems: Studies methods for storing, accessing, and managing files on computing devices.",
                "Distributed Computing Architecture: Investigates architectures and models for coordinating tasks across multiple computing nodes.",
                "Web Technology: Encompasses web development, frameworks, and technologies for building internet applications.",
                "Programming Language Topics: Studies the design, implementation, paradigms, and features of programming languages."
            ]

            # self.class_emb = torch.tensor(np.load(f"./datasets/{self.name}/raw/class_emb.npy"), dtype=torch.float)
        else:
            self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)
            self.class_name = []

    @property
    def processed_file_paths(self):
        return osp.join(self.processed_dir, f"{self.name}.graph")

    # Random data split
    def data_split(self, train_ratio, val_ratio, test_ratio):
        indices = np.arange(self.x.shape[0])
        np.random.shuffle(indices)
        train_split_index = int(train_ratio * len(self.x))
        val_split_index = int((train_ratio + val_ratio) * len(self.x))
        test_split_index = int(
            (train_ratio + val_ratio + test_ratio) * len(self.x))
        train_idx = indices[:train_split_index]
        val_idx = indices[train_split_index:val_split_index]
        test_idx = indices[val_split_index:test_split_index]
        return train_idx, val_idx, test_idx

    # def data_split(self, train_ratio, val_ratio, test_ratio, device='cuda'):
    #     num_nodes = self.x.shape[0]
    #     indices = torch.randperm(num_nodes, device=device)

    #     train_split_index = int(train_ratio * num_nodes)
    #     val_split_index = int((train_ratio + val_ratio) * num_nodes)
    #     test_split_index = int((train_ratio + val_ratio + test_ratio) * num_nodes)

    #     train_idx = indices[:train_split_index]
    #     val_idx = indices[train_split_index:val_split_index]
    #     test_idx = indices[val_split_index:test_split_index]

    #     return train_idx, val_idx, test_idx

    # Load processed data
    def read_file(self):
        # The processed `.graph` file is only a fast cache of the base dataset.
        # It does not encode any robustness scenario metadata.
        with open(self.processed_file_paths, "rb") as cache:
            self.data = pkl.load(cache)
        self.edge = self.data.edge
        self.node = self.data.node
        self.x = self.data.x
        self.y = self.data.y
        self.adj = self.data.adj
        self.num_features = self.data.num_features
        self.num_classes = self.data.num_classes
        self.num_targets = self.data.num_targets
        self.num_node = self.data.num_node
        self.num_edge = self.data.num_edge

    # Data preprocess
    def process(self):
        features_path = osp.join(self.processed_dir, "x.npy")
        if not osp.exists(features_path):
            raise FileNotFoundError(
                f"Missing processed feature file: {features_path}. "
                "Run `python build_embeddings.py --data <dataset>` first."
            )
        labels = np.load(osp.join(self.raw_dir, "y.npy"))
        num_node = len(labels)
        features = load_feature_matrix(features_path, num_node)
        edge_index = load_edge_index(osp.join(self.raw_dir, "edge_index.npy"), num_node)

        edges = torch.tensor(edge_index).t()
        undirected = torch.cat((edges, edges.flip(dims=[1])), dim=0)
        row, col = torch.unique(undirected, dim=0).t()
        graph = Graph(
            row, col, torch.ones(len(row)), num_node,
            x=torch.FloatTensor(features), y=torch.LongTensor(labels),
        )

        try:
            with atomic_output(self.processed_file_paths, "wb") as cache:
                pkl.dump(graph, cache)
        except PermissionError:
            # On Windows another process may already be reading the cache it published.
            if not osp.isfile(self.processed_file_paths):
                raise


class SubUnDirDataset():
    def __init__(self, texts, features, labels, edge_index, num_node, num_classes, data_name, need_graph=True):
        row, col = edge_index
        edge_weight = torch.ones(len(row))
        self.edge =Edge(row=row, col=col, edge_weight=edge_weight, num_node=num_node)
        self.x = features
        self.y = labels
        self.adj = self.edge.sparse_matrix
        self.num_features = features.shape[1]
        self.num_classes = num_classes
        self.num_targets = num_classes
        self.num_node = num_node
        self.num_edge = edge_index.shape[1]
        self.texts = texts
        self.name = data_name
        
        if need_graph:
            self.graph = nx.from_scipy_sparse_array(self.adj)
        self.keep_nodes = torch.tensor([i for i in range(self.num_node)], dtype=torch.int)

        if self.name == "cora":
            self.class_name = [
                'Case Based', 'Genetic Algorithms', 'Neural Networks',
                'Probabilistic Methods', 'Reinforcement Learning',
                'Rule Learning', 'Theory'
            ]
        elif self.name == "citeseer":
            self.class_name = [
                'Agents', 'Machine Learning', 'Information Retrieval',
                'Database', 'Human-computer Interaction',
                'Artificial Intelligence'
            ]
        elif self.name == 'pubmed':
            self.class_name = [
                'Diabetes Mellitus Experimental', 'Diabetes Mellitus Type 1',
                'Diabetes Mellitus Type 2'
            ]
        elif self.name == 'history':
            self.class_name = [
                'World', 'Americas', 'Asia', 'Military', 'Europe', 'Russia',
                'Africa', 'Ancient Civilizations', 'Middle East',
                'Historical Study & Educational Resources',
                'Australia & Oceania', 'Arctic & Antarctica'
            ]

        elif self.name == 'photo':
            self.class_name = [
                'Film Photography', 'Video', 'Digital Cameras', 'Accessories',
                'Binoculars & Scopes', 'Lenses', 'Bags & Cases',
                'Lighting & Studio', 'Flashes', 'Tripods & Monopods',
                'Underwater Photography', 'Video Surveillance'
            ]

            self.class_description = [
                "Film Photography: Rediscover traditional film photography with a variety of cameras, film stocks, and darkroom equipment for a vintage aesthetic.",
                "Video: Elevate your videography with professional equipment, including camcorders, drones, gimbals, and editing software.",
                "Digital Cameras: Upgrade to advanced digital cameras, including DSLRs, mirrorless models, and bundles for high-quality photography.",
                "Accessories: Enhance your photography with essential accessories like memory cards, batteries, grips, and remote controls.",
                "Binoculars & Scopes: Focus on distant subjects with high-quality binoculars and scopes for birdwatching, nature observation, and stargazing.",
                "Lenses: Expand creative possibilities with a wide range of camera lenses, from wide-angle to telephoto and prime to zoom.",
                "Bags & Cases: Protect your gear with durable and stylish bags and cases, including backpacks, messenger bags, and roller cases.",
                "Lighting & Studio: Achieve perfect illumination and creative effects with professional lighting and studio equipment.",
                "Flashes: Illuminate subjects with precision using high-performance camera flashes, from compact to powerful studio strobes.",
                "Tripods & Monopods: Capture steady, blur-free shots with sturdy tripods and monopods for both photography and videography.",
                "Underwater Photography: Explore underwater photography with waterproof cameras, housings, and accessories for stunning marine life shots.",
                "Video Surveillance: Improve security with advanced video surveillance systems, including IP cameras, recorders, and monitoring software."
            ]

        elif self.name == 'children':
            self.class_name = [
                'Literature & Fiction', 'Animals',
                'Growing Up & Facts of Life', 'Fairy Tales Folk Tales & Myths',
                'Activities Crafts & Games', 'Action & Adventure',
                'Geography & Cultures', 'Education & Reference',
                'Arts Music & Photography', 'Holidays & Celebrations',
                'Science Nature & How It Works', 'Biographies'
            ]

        elif self.name == 'amazonratings':
            self.class_name = [
                '5 score', '4.5 score', '4 score', '3.5 score', '0-3 score'
            ]

        elif self.name in ['instagram', 'reddit']:

            if self.name == 'instagram':
                self.class_name = ['Commercial User', 'Normal User']
            elif self.name == 'reddit':
                self.class_name = ['Popular User', 'Unpopular User']
        elif self.name == 'wikics':
            self.class_name = [
                'Computational Linguistics', 'Databases', 'Operating Systems',
                'Computer Architecture', 'Computer Security',
                'Internet Protocols', 'Computer File Systems',
                'DistributComputing Architecture', 'Web Technology',
                'Programming Language Topics'
            ]

            self.class_description = [
                "Computational Linguistics: The study of using computational methods to analyze, understand, and generate natural language.",
                "Databases: Focuses on the organization, storage, retrieval, and management of data.",
                "Operating Systems: Explores the principles of design, resource management, and process scheduling in operating systems.",
                "Computer Architecture: Examines the structure of computer hardware and its impact on performance and efficiency.",
                "Computer Security: Involves mechanisms and techniques to protect information systems and ensure privacy.",
                "Internet Protocols: Covers the rules and standards for communication across computer networks, such as TCP/IP.",
                "Computer File Systems: Studies methods for storing, accessing, and managing files on computing devices.",
                "Distributed Computing Architecture: Investigates architectures and models for coordinating tasks across multiple computing nodes.",
                "Web Technology: Encompasses web development, frameworks, and technologies for building internet applications.",
                "Programming Language Topics: Studies the design, implementation, paradigms, and features of programming languages."
            ]
        
        elif self.name == "arxiv":
            self.class_name = [
                "Artificial Intelligence",
                "Computer Architecture",
                "Computational Complexity",
                "Computational Engineering, Finance, and Science",
                "Computational Geometry",
                "Computation and Language",
                "Cryptography and Security",
                "Computer Vision and Pattern Recognition",
                "Computers and Society",
                "Databases",
                "Distributed, Parallel, and Cluster Computing",
                "Digital Libraries",
                "Discrete Mathematics",
                "Data Structures and Algorithms",
                "Emerging Technologies",
                "Formal Languages and Automata Theory",
                "General Literature",
                "Graphics",
                "Computer Science and Game Theory",
                "Human-Computer Interaction",
                "Information Retrieval",
                "Information Theory",
                "Machine Learning",
                "Logic in Computer Science",
                "Multiagent Systems",
                "Multimedia",
                "Mathematical Software",
                "Numerical Analysis",
                "Neural and Evolutionary Computing",
                "Networking and Internet Architecture",
                "Other Computer Science",
                "Operating Systems",
                "Performance",
                "Programming Languages",
                "Robotics",
                "Symbolic Computation",
                "Sound",
                "Software Engineering",
                "Social and Information Networks",
                "Systems and Control"
            ]


        self.train_idx, self.val_idx, self.test_idx = self.data_split(0.6, 0.2, 0.2)
    
    def data_split(self, train_ratio, val_ratio, test_ratio):
        indices = np.arange(self.x.shape[0])
        np.random.shuffle(indices)
        train_split_index = int(train_ratio * len(self.x))
        val_split_index = int((train_ratio + val_ratio) * len(self.x))
        test_split_index = int(
            (train_ratio + val_ratio + test_ratio) * len(self.x))
        train_idx = indices[:train_split_index]
        val_idx = indices[train_split_index:val_split_index]
        test_idx = indices[val_split_index:test_split_index]
        return train_idx, val_idx, test_idx

