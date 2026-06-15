import argparse
import h5py


def print_structure(name, obj):
    if isinstance(obj, h5py.Dataset):
        print(f'{name}: shape={obj.shape}, dtype={obj.dtype}')
    else:
        print(f'{name}/')


def main():
    parser = argparse.ArgumentParser(description="Inspect HDF5 file structure.")
    parser.add_argument("file", help="Path to the HDF5 file to inspect")
    args = parser.parse_args()

    f = h5py.File(args.file, 'r')
    f.visititems(print_structure)
    f.close()
    print("DONE")


if __name__ == "__main__":
    main()
