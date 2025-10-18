import argparse
import mimetypes

from lib.describe_image import command

def main():
    parser = argparse.ArgumentParser(description="")

    parser.add_argument("--image", type=str, help="")
    parser.add_argument("--query", type=str, help="")

    args = parser.parse_args()

    image = args.image
    query = args.query

    if image is None or query is None:
        parser.print_help()
        return

    command(image, query)


if __name__ == "__main__":
    main()
