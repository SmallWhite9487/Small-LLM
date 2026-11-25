import argparse
import codecs
import hashlib
import sys
from pathlib import Path


RAW_TEXT_DIR = Path(__file__).resolve().parents[2] / "TrainingData" / "sources" / "raw_text"
CHUNK_SIZE = 1024 * 1024


def inspect_file(path):
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")()
    character_count = 0
    try:
        with path.open("rb") as file:
            while chunk := file.read(CHUNK_SIZE):
                digest.update(chunk)
                character_count += sum(not character.isspace() for character in decoder.decode(chunk))
            character_count += sum(not character.isspace() for character in decoder.decode(b"", final=True))
    except (OSError, UnicodeError) as error:
        raise RuntimeError(f"Could not read UTF-8 text file {path}: {error}") from error
    return digest.hexdigest(), character_count


def scan(root, minimum_characters):
    if not root.is_dir():
        raise FileNotFoundError(f"Raw text directory not found: {root}")
    groups = {}
    short_files = []
    skipped_links = []
    for path in sorted(root.rglob("*.txt")):
        if path.is_symlink():
            skipped_links.append(path)
            continue
        if not path.is_file():
            continue
        digest, count = inspect_file(path)
        groups.setdefault(digest, []).append(path)
        if count < minimum_characters:
            short_files.append((path, count))
    return [paths for paths in groups.values() if len(paths) > 1], short_files, skipped_links


def delete_duplicates(groups):
    for paths in groups:
        keeper = paths[0]
        if keeper.is_symlink():
            raise RuntimeError(f"Refusing to use symbolic link as keeper: {keeper}")
        expected, _ = inspect_file(keeper)
        for duplicate in paths[1:]:
            if duplicate.is_symlink():
                raise RuntimeError(f"Refusing to delete symbolic link: {duplicate}")
            actual, _ = inspect_file(duplicate)
            if actual != expected:
                raise RuntimeError(f"Files changed since scan; refusing to delete: {duplicate}")
            duplicate.unlink()
            print(f"Deleted duplicate: {duplicate}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Preview exact duplicate and short UTF-8 training text files."
    )
    parser.add_argument(
        "--min-characters", type=int, default=200,
        help="Flag files with fewer non-whitespace characters than this (default: 200).",
    )
    parser.add_argument(
        "--delete-duplicates", action="store_true",
        help="Delete duplicate copies after scanning, retaining the first sorted path.",
    )
    args = parser.parse_args(argv)
    if args.min_characters < 0:
        parser.error("--min-characters must be non-negative")

    try:
        duplicates, short_files, skipped_links = scan(RAW_TEXT_DIR, args.min_characters)
        for paths in duplicates:
            print(f"Duplicate group (keep): {paths[0]}")
            for path in paths[1:]:
                print(f"  duplicate: {path}")
        for path, count in short_files:
            print(f"Short text ({count} non-whitespace characters): {path}")
        for path in skipped_links:
            print(f"Skipped symbolic link: {path}")
        duplicate_count = sum(len(paths) - 1 for paths in duplicates)
        print(
            f"Found {len(duplicates)} duplicate groups ({duplicate_count} extra files), "
            f"{len(short_files)} short files, and {len(skipped_links)} skipped symbolic links."
        )
        if args.delete_duplicates:
            delete_duplicates(duplicates)
        else:
            print("Preview only; no files deleted. Use --delete-duplicates to remove duplicate copies.")
        if short_files:
            print("Short files are reported for manual review and are never deleted automatically.")
    except (OSError, UnicodeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
