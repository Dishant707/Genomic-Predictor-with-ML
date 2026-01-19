#!/usr/bin/env python3
"""
Generate Dummy DNA Sequence Data for Promoter Classification

This script generates:
- 100 positive sequences (containing known promoter motifs)
- 100 negative sequences (random GC-matched DNA without promoter motifs)

Output: data/promoters.fasta and data/non_promoters.fasta
"""

import random
import os
from pathlib import Path

# Seed for reproducibility
random.seed(42)

# Known promoter motifs (common bacterial and eukaryotic elements)
PROMOTER_MOTIFS = [
    "TATAAA",      # TATA box (eukaryotic)
    "TATAAT",      # Pribnow box / -10 element (prokaryotic)
    "TTGACA",      # -35 element (prokaryotic)
    "CAAT",        # CAAT box
    "GGGCGG",      # GC box (Sp1 binding)
    "TGACTCA",     # AP-1 binding site
]

# Sequence parameters
SEQ_LENGTH = 200
NUM_POSITIVE = 100
NUM_NEGATIVE = 100
GC_CONTENT = 0.5  # Target GC content


def generate_random_dna(length: int, gc_content: float = 0.5) -> str:
    """Generate random DNA sequence with specified GC content."""
    gc_count = int(length * gc_content)
    at_count = length - gc_count
    
    # Create nucleotide pool
    nucleotides = (
        ['G'] * (gc_count // 2) +
        ['C'] * (gc_count - gc_count // 2) +
        ['A'] * (at_count // 2) +
        ['T'] * (at_count - at_count // 2)
    )
    
    random.shuffle(nucleotides)
    return ''.join(nucleotides)


def generate_promoter_sequence(length: int) -> str:
    """Generate a positive sequence containing promoter motifs."""
    # Start with random DNA
    seq = list(generate_random_dna(length))
    
    # Insert 1-3 random promoter motifs at random positions
    num_motifs = random.randint(1, 3)
    motifs_to_insert = random.sample(PROMOTER_MOTIFS, min(num_motifs, len(PROMOTER_MOTIFS)))
    
    for motif in motifs_to_insert:
        # Find a valid position to insert the motif
        max_pos = length - len(motif)
        if max_pos > 0:
            pos = random.randint(0, max_pos)
            # Insert motif
            for i, base in enumerate(motif):
                seq[pos + i] = base
    
    return ''.join(seq)


def generate_non_promoter_sequence(length: int) -> str:
    """Generate a negative sequence (GC-matched, no promoter motifs)."""
    while True:
        seq = generate_random_dna(length, GC_CONTENT)
        # Ensure no promoter motifs are present
        has_motif = any(motif in seq for motif in PROMOTER_MOTIFS)
        if not has_motif:
            return seq


def write_fasta(sequences: list, labels: list, filename: str) -> None:
    """Write sequences to FASTA format."""
    with open(filename, 'w') as f:
        for i, (seq, label) in enumerate(zip(sequences, labels)):
            f.write(f">{label}_{i+1:03d}\n")
            # Write sequence in lines of 60 characters
            for j in range(0, len(seq), 60):
                f.write(seq[j:j+60] + "\n")


def calculate_gc_content(seq: str) -> float:
    """Calculate GC content of a sequence."""
    gc = seq.count('G') + seq.count('C')
    return gc / len(seq)


def main():
    # Create output directory
    script_dir = Path(__file__).parent.parent
    data_dir = script_dir / "data"
    data_dir.mkdir(exist_ok=True)
    
    print("Generating dummy DNA sequence data...")
    print(f"Sequence length: {SEQ_LENGTH} bp")
    print(f"Target GC content: {GC_CONTENT * 100}%")
    print()
    
    # Generate positive sequences (promoters)
    print(f"Generating {NUM_POSITIVE} positive sequences (promoters)...")
    promoter_seqs = [generate_promoter_sequence(SEQ_LENGTH) for _ in range(NUM_POSITIVE)]
    promoter_labels = ["promoter"] * NUM_POSITIVE
    
    # Calculate average GC content for promoters
    avg_gc_promoters = sum(calculate_gc_content(s) for s in promoter_seqs) / len(promoter_seqs)
    print(f"  Average GC content: {avg_gc_promoters*100:.1f}%")
    
    # Generate negative sequences (non-promoters)
    print(f"Generating {NUM_NEGATIVE} negative sequences (non-promoters)...")
    non_promoter_seqs = [generate_non_promoter_sequence(SEQ_LENGTH) for _ in range(NUM_NEGATIVE)]
    non_promoter_labels = ["non_promoter"] * NUM_NEGATIVE
    
    # Calculate average GC content for non-promoters
    avg_gc_non = sum(calculate_gc_content(s) for s in non_promoter_seqs) / len(non_promoter_seqs)
    print(f"  Average GC content: {avg_gc_non*100:.1f}%")
    
    # Write FASTA files
    promoter_file = data_dir / "promoters.fasta"
    non_promoter_file = data_dir / "non_promoters.fasta"
    
    write_fasta(promoter_seqs, promoter_labels, promoter_file)
    write_fasta(non_promoter_seqs, non_promoter_labels, non_promoter_file)
    
    print()
    print(f"✅ Saved {NUM_POSITIVE} promoter sequences to: {promoter_file}")
    print(f"✅ Saved {NUM_NEGATIVE} non-promoter sequences to: {non_promoter_file}")
    
    # Show sample motifs found in promoters
    print()
    print("Sample motifs in promoter sequences:")
    for i, seq in enumerate(promoter_seqs[:3]):
        found_motifs = [m for m in PROMOTER_MOTIFS if m in seq]
        print(f"  Sequence {i+1}: {', '.join(found_motifs)}")


if __name__ == "__main__":
    main()
