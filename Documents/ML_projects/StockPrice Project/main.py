import argparse
from src.training import main as train_main
from src.predict import main as predict_main

def main():
    parser = argparse.ArgumentParser(description="Stock Price Prediction CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Train subcommand
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument(
        "--file",
        type=str,
        required=True,
        help="Path to the stock dataset (CSV)"
    )

    # Predict subcommand
    predict_parser = subparsers.add_parser("predict", help="Make predictions")
    predict_parser.add_argument(
        "--file",
        type=str,
        default="data/raw/stock_data.csv",
        help="Path to the stock dataset (CSV)"
    )
    predict_parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Number of days to predict"
    )

    args = parser.parse_args()

    if args.command == "train":
        train_main(args.file)
    elif args.command == "predict":
        predict_main(args.file, args.days)

if __name__ == "__main__":
    main()


