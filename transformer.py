from comet_ml import Experiment
from preprocess import *
from model import Transformer
import argparse
from torch import nn

hyper_params = {
    "batch_size": 100,
    "num_epochs": 3,
    "learning_rate": 0.01,
    "transformer_size": 512
}





# Train the Model
def train(model, train_loader, experiment):
    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=hyper_params['learning_rate'])

    # TRAINING LOOP
    model = model.train()
    with experiment.train():
        for epoch in range(hyper_params['num_epochs']):
            for i, (inputs, labels, lengths) in enumerate(train_loader):
                optimizer.zero_grad()
                outputs = model(inputs)
                print(outputs.size())
                loss = criterion(outputs.transpose(1, 2), labels)
                loss.backward()
                optimizer.step()
                print(loss)


# Test the Model
def test(model, test_loader, experiment):
    # define loss function, total_loss, and word_count
    loss_fn = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")  # returns total CE loss per batch
    total_loss = 0
    word_count = 0

    # TEST LOOP
    model = model.eval()
    with experiment.validate():
        for i, (inputs, labels, lengths) in enumerate(test_loader):
            with torch.no_grad():
                outputs = model(inputs)
            loss = loss_fn(outputs.transpose(1, 2), labels)
            total_loss += loss
            word_count += sum(lengths)
            print(loss)
        avg_loss = total_loss / word_count  # avg loss over entire val set
        perplexity = torch.exp(avg_loss).item()
        print("perplexity:", perplexity)
        experiment.log_metric("perplexity", perplexity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("train_file")
    parser.add_argument("test_file")
    parser.add_argument("-l", "--load", action="store_true",
                        help="load model.pt")
    parser.add_argument("-s", "--save", action="store_true",
                        help="save model.pt")
    parser.add_argument("-T", "--train", action="store_true",
                        help="run training loop")
    parser.add_argument("-t", "--test", action="store_true",
                        help="run testing loop")
    args = parser.parse_args()
    print(args.train_file)
    print(args.test_file)
    experiment = Experiment(project_name="transformer")
    experiment.log_parameters(hyper_params)
    # seq_len or window size
    seq_len = 50
    # Data Loader (Input Pipeline)
    train_loader = load_dataset(args.train_file, seq_len, hyper_params['batch_size'])
    test_loader = load_dataset(args.test_file, seq_len, hyper_params['batch_size'], word2id=train_loader.dataset.word2id)
    assert train_loader.dataset.vocab_size == test_loader.dataset.vocab_size
    vocab_size = train_loader.dataset.vocab_size


    # Initialize your transformer using the hyper-parameters
    model = Transformer(
        transformer_sz=hyper_params['transformer_size'],
        vocab_sz=vocab_size,
        seq_len=seq_len
    )

    if args.load:
        print("loading saved model...")
        model.load_state_dict(torch.load('./model.pt'))
    if args.train:
        print("running training loop...")
        train(model, train_loader, experiment)
    if args.test:
        print("testing reranker...")
        test(model, test_loader, experiment)
    if args.save:
        print("saving model...")
        torch.save(model.state_dict(), './model.pt')