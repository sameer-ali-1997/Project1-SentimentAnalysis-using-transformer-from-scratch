import torch.nn as nn
import torch
import math
from Positional_encoder import PositionalEmbedding

class SentimentEncoder(nn.Module):
    def __init__(self,vocab_size,embedding_dim,nhead,num_layers,num_classes,max_len=5000):
        super().__init__()
        self.embedding_dim=embedding_dim

        #1
        self.embedding=nn.Embedding(vocab_size,embedding_dim)

        #2
        self.pos_encoder=PositionalEmbedding(embedding_dim)

        #3
        encoder_layer=nn.TransformerEncoderLayer(d_model=embedding_dim,nhead=nhead,
                                                 batch_first=True,
                                                 dropout=0.3)
        #4
        self.encoder=nn.TransformerEncoder(encoder_layer,num_layers=num_layers)

        #5
        self.classifer=nn.Linear(embedding_dim,num_classes)

    def forward(self,X):
        X=self.embedding(X)*math.sqrt(self.embedding_dim)
        X=X.permute(1,0,2)# Note: We move Seq_Len to the front because standard Transformers expect [Seq, Batch, Dim] Shape: [128, 8, 64]
        X=self.pos_encoder(X)
        X=self.encoder(X)
        X=X.permute(1,0,2)# We revert shape back to [Batch, Seq, Dim] to make averaging easier
        X = X.mean(dim=1)
        X=self.classifer(X)
        return X

if __name__=="__main__":
    obj=SentimentEncoder()
    pass