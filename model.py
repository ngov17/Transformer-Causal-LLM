import torch
import torch.nn as nn
import numpy as np
import math
import copy


class Transformer(nn.Module):
    """
        Stacked Transformer architecture for Language Modelling
        Consists of only stacked transformer encoders followed by a linear layer
        to output probabilities.
    """
    def __init__(self, transformer_sz, vocab_sz, seq_len, n_layers=6, n_heads=8, d_ff=2048):
        super(Transformer, self).__init__()

        # hyperparams:
        self.transformer_sz = transformer_sz
        self.vocab_sz = vocab_sz
        self.seq_len = seq_len
        self.n_layers = n_layers

        # Layers
        self.embeddings = nn.Embedding(
                num_embeddings=self.vocab_sz,
                embedding_dim=self.transformer_sz,
            )

        self.attention = MultiHeadedAttention(n_heads=n_heads, d_inp=self.transformer_sz, d_k=int(self.transformer_sz/n_heads),
                                              d_v=int(self.transformer_sz/n_heads))
        self.pos_wise_ff_layer = PositionWiseFeedForward(self.transformer_sz, d_ff)
        self.encoder_layer = TransformerEncoderLayer(transformer_sz, self.attention, self.pos_wise_ff_layer)
        self.encoder = TransformerEncoder(self.n_layers, self.encoder_layer)
        # linear layer to output probability distribution over vocabulary
        self.ff = nn.Linear(self.transformer_sz, self.vocab_sz)

    def forward(self, inputs):
        """

        :param inputs: bsz x seq_len
        :return:
        """
        # embedding layer
        embeddings = self.embeddings(inputs)    # bsz x seq_len x emb_sz
        # add positional encodings to embeddings
        positional_encoding(embeddings)
        # pass it through the stack of transformer encoders
        encoder_output = self.encoder(embeddings)
        # get final logits over vocabulary size
        logits = self.ff(encoder_output)

        return logits


class TransformerEncoder(nn.Module):
    def __init__(self, n_layers, encoder_layer):
        super(TransformerEncoder, self).__init__()
        self.n_layers = n_layers

        # layers
        self.encoder_layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(n_layers)]
        )

    def forward(self, inputs):
        output = inputs
        for encoder_layer in self.encoder_layers:
            output = encoder_layer(output)
        return output


class TransformerEncoderLayer(nn.Module):
    def __init__(self, transformer_size, att_layer, pos_wise_ff_layer):
        super(TransformerEncoderLayer, self).__init__()
        # initialization and hyper params
        self.transformer_sz = transformer_size

        # layers
        self.att = att_layer
        self.layer_norm_att = LayerNorm(transformer_size)
        self.ff = pos_wise_ff_layer
        self.layer_norm_ff = LayerNorm(transformer_size)

    def forward(self, inputs):
        """

        :param inputs: bsz x seq_len x embedding_sz
        :return: tensor of bsz x seq_len x embedding_size
        """
        # Multi Headed attention
        att = self.att(inputs)
        # residual connection and layer norm
        att = att + inputs
        att = self.layer_norm_att(att)

        # Position wise Feed Forward
        output = self.ff(att)

        # residual connection and layer norm:
        output = att + output
        output = self.layer_norm_ff(output)

        return output


class LayerNorm(nn.Module):
    """
        Layer Normalization calculated according to paper "Layer Normalization"
    """
    def __init__(self, sz, epsilon=1e-6):
        super(LayerNorm, self).__init__()

        # learnable parameters:
        self.gamma = nn.Parameter(torch.randn(sz))
        self.beta = nn.Parameter(torch.randn(sz))
        self.epsilon = epsilon


    def forward(self, inputs):
        mean = torch.mean(inputs, -1, keepdim=True)
        variance = torch.var(inputs, -1, keepdim=True)
        # normalization
        normalized_inputs = (inputs - mean) / torch.sqrt(variance + self.epsilon)
        # scaling and shifting according to learned parameters
        output = self.gamma*normalized_inputs + self.beta

        return output

class PositionWiseFeedForward(nn.Module):
    """
        Implements FFN(x) = max(0, xW1 + b1)W2 + b2 from "Attention is All You Need"
    """
    def __init__(self, d_inp, d_ff):
        super(PositionWiseFeedForward, self).__init__()

        self.linear1 = nn.Linear(d_inp, d_ff)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(d_ff ,d_inp)


    def forward(self, inputs):
        return self.linear2(self.relu(self.linear1(inputs)))


# ATTENTION:

# Single Attention head
class AttentionHead(nn.Module):
    def __init__(self, d_inp, d_k, d_v):
        super(AttentionHead, self).__init__()

        # define softmax function
        self.softmax = torch.nn.Softmax(-1)

        self.w_query = nn.Parameter(torch.randn(d_inp, d_k))
        self.w_keys = nn.Parameter(torch.randn(d_inp, d_k))
        self.w_values = nn.Parameter(torch.randn(d_inp, d_v))

    def forward(self, inputs_Q, inputs_K, inputs_V):
        # calculate Q, K, V from weights
        Q = torch.matmul(inputs_Q, self.w_query)
        K = torch.matmul(inputs_K, self.w_keys)
        V = torch.matmul(inputs_V, self.w_values)

        return self.scaled_dot_product_attention(Q, K, V)

    def scaled_dot_product_attention(self, Q, K, V):
        # calculates attention
        # attention(Q, K, V) = softmax(QK^T/root(d_k))V
        att_logits = torch.matmul(Q, K.transpose(1, 2)) # bsz x seq_len x seq_len
        d_k = Q.size(-1)
        scaled_att_logits = att_logits / (d_k ** 2)
        att = self.softmax(scaled_att_logits)
        # masking
        att = torch.tril(att)
        output = torch.matmul(att, V)
        return output



# Mutliheaded Attention
class MultiHeadedAttention(nn.Module):
    def __init__(self, n_heads, d_inp, d_k, d_v):
        super(MultiHeadedAttention, self).__init__()
        self.att_heads = nn.ModuleList(
            [AttentionHead(d_inp, d_k, d_v) for _ in range(n_heads)]
        )
        self.linear = nn.Linear(n_heads * d_v, d_inp)

    def forward(self, inputs):
        concatenated_heads = torch.cat([att_head(inputs, inputs, inputs) for att_head in self.att_heads], dim=-1)
        output = self.linear(concatenated_heads)
        return output


# function that returns absolute positional encodings
def positional_encoding(inputs):
    """

    :param inputs: tensor of bsz x seq_len x embedding_sz
    :return: inputs + pos_encoding(inputs)
    """
    seq_len = inputs.size(1)
    emb_sz = inputs.size(-1)
    pos_encoding = torch.zeros(seq_len, emb_sz)
    position = torch.arange(0, seq_len).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, emb_sz, 2) *
                         -(math.log(10000.0) / emb_sz))
    pos_encoding[:, 0::2] = torch.sin(position * div_term)
    pos_encoding[:, 1::2] = torch.cos(position * div_term)

    return inputs + pos_encoding.unsqueeze(0)



