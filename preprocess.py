from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch
import numpy as np

PAD = "</pad>"  # pad token
EOS = "</eos>"  # end of sentence token

class TransformerDataset(Dataset):
    def __init__(self, input_file, seq_len, word2id=None):
        """
        Read and parse the train file line by line. Create a vocabulary
        dictionary that maps all the unique tokens from your data as
        keys to a unique integer value. Then vectorize your
        data based on your vocabulary dictionary.

        :param input_file: the data file pathname
        """
        # TODO: read the input file line by line and put the lines in a list.

        # TODO: split the whole file (including both training and validation
        # data) into words and create the corresponding vocab dictionary.

        # TODO: create inputs and labels for both training and validation data
        #       and make sure you pad your inputs.

        # Hint: remember to add start and pad to create inputs and labels

        # open file and load raw text data
        with open(input_file) as f:
            self.raw = f.read().strip().split("\n")

        self.vocab = set()
        self.raw_inputs = []
        self.window_sz = seq_len

        # build vocab:
        for line in self.raw[1:]:
            split = line.strip().split()
            self.raw_inputs.append(split)
            # remove repeating characters from the sentence:
            split = set(split)
            # remove "STOP" as we are treating sentences independently:
            split.remove("STOP")
            self.vocab = self.vocab.union(split)

        self.length = len(self.raw_inputs)

        # set the pad_token_idx to 0:
        pad_token_idx = 0
        # set the eos_token_idx to 1
        eos_token_idx = 1
        if word2id is not None:
            self.word2id = word2id
        else:
            self.word2id = {}
            self.word2id[PAD] = pad_token_idx
            self.word2id[EOS] = eos_token_idx

        # fill in  the rest of word2id
        id = len(self.word2id)
        for word in self.vocab:
            if word not in self.word2id:
                self.word2id[word] = id
                id += 1

        self.vocab_size = len(self.word2id)

        # construct input data
        self.input = []  # input and labels for lstm, (no_inputs * wsz + 1), first wsz (50) elem inp, last 50 lab
        self.lengths = []  # actual lengths of each input (no_inputs, )
        for line in self.raw_inputs:
            l_line = len(line)
            window = []
            act_len = 0
            for i in range(self.window_sz + 1):
                if i < l_line - 1:
                    window.append(self.word2id[line[i]])
                    act_len += 1 if i < 50 else 0
                else:
                    window.append(eos_token_idx if i == l_line else pad_token_idx)  # pad the rest
            self.lengths.append(act_len)
            self.input.append(window)

        self.vectorized_input = np.array(self.input)

    def __len__(self):
        """
        len should return a the length of the dataset

        :return: an integer length of the dataset
        """
        # TODO: Override method to return length of dataset
        return self.length

    def __getitem__(self, idx):
        """
        getitem should return a tuple or dictionary of the data at some index

        :param idx: the index for retrieval

        :return: tuple or dictionary of the data
        """
        # TODO: Override method to return the items in dataset

        # return inputs(no_inp x wsz), labels(no_inp x wsz), lengths(no_inp, )
        return torch.tensor(self.vectorized_input[idx, :-1]), torch.tensor(self.vectorized_input[idx, 1:]), \
            self.lengths[idx]


def load_dataset(fn, seq_len, batch_size, word2id=None):
    """
    :param fn: filename for the dataset
    :return: (torch.utils.data.DataLoader, torch.utils.data.DataLoader) for train and test
    :Comment: You don't have to shuffle the test dataset
    """
    dataset = TransformerDataset(fn, seq_len, word2id=word2id)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader





