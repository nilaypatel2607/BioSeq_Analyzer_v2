import streamlit as st
import pandas as pd
import plotly.express as px
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from io import StringIO
from datetime import datetime

# Page Configuration
st.set_page_config(
    page_title="BioSeq Analyzer V2",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 BioSeq Analyzer V2")
st.subheader("Advanced Genome Analysis Platform")

st.markdown("""
DNA sequence analysis with:
- FASTA upload & manual sequence entry
- Nucleotide composition & visualization
- GC and AT content calculation
- Reverse complement generation
- DNA to protein translation (3 reading frames)
- Open Reading Frame (ORF) detection
- GC sliding-window analysis
- Multiple FASTA genome comparison
- Downloadable full analysis reports
""")

VALID_BASES = set("ACGTRYSWKMBDHVN")


# ---------------- HELPER FUNCTIONS ---------------- #

def clean_sequence(sequence: str) -> str:
    """Removes FASTA headers, spaces, digits, and converts to uppercase."""
    lines = sequence.splitlines()
    cleaned = "".join(
        line.strip()
        for line in lines
        if not line.strip().startswith(">")
    )
    # Remove spaces and digits (e.g., if copied from GenBank format)
    cleaned = "".join(ch for ch in cleaned if not ch.isdigit() and not ch.isspace())
    return cleaned.upper()


def validate_sequence(sequence: str):
    """Validates if the sequence contains only valid IUPAC DNA bases."""
    if not sequence:
        return False, "No DNA sequence provided."

    invalid = set(sequence) - VALID_BASES
    if invalid:
        return False, f"Invalid characters found: {', '.join(sorted(invalid))}"

    return True, "Sequence is valid."


def nucleotide_count(sequence: str) -> dict:
    """Counts standard nucleotides (A, T, G, C, N)."""
    return {
        base: sequence.count(base)
        for base in "ATGCN"
    }


def calculate_gc(sequence: str) -> float:
    """Calculates GC percentage based on unambiguous ATGC bases."""
    total = sum(sequence.count(base) for base in "ATGC")
    if total == 0:
        return 0.0
    return ((sequence.count("G") + sequence.count("C")) / total) * 100


def calculate_at(sequence: str) -> float:
    """Calculates AT percentage based on unambiguous ATGC bases."""
    total = sum(sequence.count(base) for base in "ATGC")
    if total == 0:
        return 0.0
    return ((sequence.count("A") + sequence.count("T")) / total) * 100


def reverse_complement(sequence: str) -> str:
    """Returns the reverse complement of a DNA sequence."""
    return str(Seq(sequence).reverse_complement())


def find_orfs(sequence: str, min_length: int = 30) -> list:
    """Detects ORFs across all 6 reading frames (+ and - strands)."""
    results = []
    strands = {
        "+": sequence,
        "-": reverse_complement(sequence)
    }
    stop_codons = {"TAA", "TAG", "TGA"}

    for strand, dna in strands.items():
        for frame in range(3):
            start = None

            for position in range(frame, len(dna) - 2, 3):
                codon = dna[position:position + 3]

                if codon == "ATG" and start is None:
                    start = position

                elif codon in stop_codons and start is not None:
                    end = position + 3
                    length = end - start

                    if length >= min_length:
                        coding_dna = dna[start:end]
                        protein = str(Seq(coding_dna).translate())

                        if strand == "+":
                            original_start = start + 1
                            original_end = end
                        else:
                            original_start = len(sequence) - end + 1
                            original_end = len(sequence) - start

                        results.append({
                            "Strand": strand,
                            "Frame": frame + 1,
                            "Start": original_start,
                            "End": original_end,
                            "Length (bp)": length,
                            "Protein": protein
                        })

                    start = None

    return results


def gc_sliding_window(sequence: str, window_size: int, step_size: int = 1) -> pd.DataFrame:
    """Calculates GC content over a sliding window with a configurable step size."""
    results = []
    for i in range(0, len(sequence) - window_size + 1, step_size):
        window = sequence[i:i + window_size]
        results.append({
            "Position": i + 1,
            "GC Content (%)": round(calculate_gc(window), 2)
        })
    return pd.DataFrame(results)


# ---------------- STREAMLIT UI ---------------- #

st.divider()
st.header("1. Upload or Enter DNA Sequence")

uploaded_file = st.file_uploader(
    "Upload FASTA file",
    type=["fasta", "fa", "fna", "txt"]
)

records = []

if uploaded_file is not None:
    try:
        fasta_text = uploaded_file.getvalue().decode("utf-8", errors="replace")
        records = list(SeqIO.parse(StringIO(fasta_text), "fasta"))

        if records:
            st.success(f"{len(records)} sequence(s) loaded successfully.")
        else:
            # Fallback if user uploaded a plain text file without '>' header
            cleaned_txt = clean_sequence(fasta_text)
            if cleaned_txt:
                records = [SeqRecord(Seq(cleaned_txt), id=uploaded_file.name)]
                st.info("Plain sequence loaded (no FASTA '>' header detected).")
            else:
                st.error("No valid FASTA records or sequence found in the uploaded file.")
    except Exception as e:
        st.error(f"Error reading file: {e}")

else:
    dna_input = st.text_area(
        "Or paste DNA sequence (FASTA or raw sequence):",
        height=150,
        placeholder=">Sequence_1\nATGCGATCGATCG..."
    )

    if dna_input.strip():
        if dna_input.strip().startswith(">"):
            records = list(SeqIO.parse(StringIO(dna_input), "fasta"))
        else:
            records = [
                SeqRecord(
                    Seq(clean_sequence(dna_input)),
                    id="Manual_Sequence"
                )
            ]


# ---------------- ANALYSIS SECTION ---------------- #

if records:
    names = [record.id for record in records]

    selected_name = st.selectbox(
        "Select sequence to analyze:",
        names
    )

    selected_record = next(
        record for record in records
        if record.id == selected_name
    )

    sequence = clean_sequence(str(selected_record.seq))
    is_valid, message = validate_sequence(sequence)

    if not is_valid:
        st.error(message)

    else:
        st.success(message)

        # 2. Genome Information
        st.divider()
        st.header("2. Genome Information")

        col1, col2, col3 = st.columns(3)
        col1.metric("Length", f"{len(sequence):,} bp")
        col2.metric("GC Content", f"{calculate_gc(sequence):.2f}%")
        col3.metric("AT Content", f"{calculate_at(sequence):.2f}%")

        # 3. Nucleotide Composition
        st.divider()
        st.header("3. Nucleotide Composition")

        counts = nucleotide_count(sequence)
        count_df = pd.DataFrame({
            "Nucleotide": list(counts.keys()),
            "Count": list(counts.values())
        })

        col_table, col_chart = st.columns([1, 2])
        with col_table:
            st.dataframe(count_df, hide_index=True, use_container_width=True)
        with col_chart:
            fig_nuc = px.bar(
                count_df,
                x="Nucleotide",
                y="Count",
                title="Nucleotide Distribution",
                color="Nucleotide"
            )
            st.plotly_chart(fig_nuc, use_container_width=True)

        # 4. Reverse Complement
        st.divider()
        st.header("4. Reverse Complement")

        reverse_seq = reverse_complement(sequence)
        st.text_area(
            "Reverse Complement:",
            reverse_seq,
            height=100
        )

        st.download_button(
            "Download Reverse Complement",
            reverse_seq,
            file_name=f"{selected_record.id}_reverse_complement.txt"
        )

        # 5. DNA to Protein Translation
        st.divider()
        st.header("5. DNA to Protein Translation")

        frame = st.selectbox(
            "Select reading frame (Forward Strand):",
            [0, 1, 2],
            format_func=lambda x: f"Frame {x + 1}"
        )

        coding_dna = sequence[frame:]
        coding_dna = coding_dna[:(len(coding_dna) // 3) * 3]

        if coding_dna:
            protein = str(Seq(coding_dna).translate())
            st.text_area(
                "Protein Sequence:",
                protein,
                height=100
            )
            st.download_button(
                "Download Protein Sequence",
                protein,
                file_name=f"{selected_record.id}_frame{frame + 1}_protein.txt"
            )
        else:
            st.warning("Sequence is too short to translate in this reading frame.")

        # 6. ORF Detection (With Session State Fix)
        st.divider()
        st.header("6. ORF Detection")

        min_orf = st.number_input(
            "Minimum ORF length (bp)",
            min_value=3,
            value=30,
            step=3
        )

        if st.button("Detect ORFs"):
            st.session_state["orf_results"] = find_orfs(sequence, int(min_orf))
            st.session_state["orf_seq_id"] = selected_record.id
            st.session_state["orf_min_len"] = int(min_orf)

        if (
            "orf_results" in st.session_state
            and st.session_state.get("orf_seq_id") == selected_record.id
        ):
            orfs = st.session_state["orf_results"]
            if orfs:
                orf_df = pd.DataFrame(orfs)
                st.success(f"{len(orfs)} ORFs detected (Min length: {st.session_state['orf_min_len']} bp).")

                st.dataframe(
                    orf_df.drop(columns=["Protein"]),
                    hide_index=True,
                    use_container_width=True
                )

                st.download_button(
                    "Download ORF Results (with Protein Sequences)",
                    orf_df.to_csv(index=False),
                    file_name=f"{selected_record.id}_orf_results.csv",
                    mime="text/csv"
                )
            else:
                st.warning("No ORFs found matching the criteria.")

            st.caption("Note: ORFs are computational predictions, not confirmed genes.")

        # 7. GC Sliding Window Analysis (With Step Size & Session State Fix)
        st.divider()
        st.header("7. GC Sliding Window Analysis")

        col_w1, col_w2 = st.columns(2)
        with col_w1:
            window_size = st.number_input(
                "Window size (bp)",
                min_value=1,
                max_value=len(sequence),
                value=min(100, len(sequence))
            )
        with col_w2:
            # Automatically scale default step size for very large genomes to prevent UI lag
            default_step = max(1, len(sequence) // 1000)
            step_size = st.number_input(
                "Step size (bp)",
                min_value=1,
                max_value=max(1, len(sequence)),
                value=default_step
            )

        if st.button("Generate GC Profile"):
            st.session_state["gc_df"] = gc_sliding_window(
                sequence,
                int(window_size),
                int(step_size)
            )
            st.session_state["gc_seq_id"] = selected_record.id

        if (
            "gc_df" in st.session_state
            and st.session_state.get("gc_seq_id") == selected_record.id
        ):
            gc_df = st.session_state["gc_df"]
            if not gc_df.empty:
                fig_gc = px.line(
                    gc_df,
                    x="Position",
                    y="GC Content (%)",
                    title=f"GC Content Across Genome ({selected_record.id})"
                )
                st.plotly_chart(fig_gc, use_container_width=True)

                st.download_button(
                    "Download GC Profile (CSV)",
                    gc_df.to_csv(index=False),
                    file_name=f"{selected_record.id}_gc_profile.csv",
                    mime="text/csv"
                )

        # 8. Multiple Genome Comparison
        st.divider()
        st.header("8. Multiple Genome Comparison")

        if len(records) > 1:
            comparison = []

            for record in records:
                seq = clean_sequence(str(record.seq))
                valid, _ = validate_sequence(seq)

                if valid:
                    comparison.append({
                        "Genome": record.id,
                        "Length (bp)": len(seq),
                        "GC Content (%)": round(calculate_gc(seq), 2),
                        "AT Content (%)": round(calculate_at(seq), 2)
                    })

            if comparison:
                comparison_df = pd.DataFrame(comparison)
                st.dataframe(comparison_df, hide_index=True, use_container_width=True)

                fig_comp = px.bar(
                    comparison_df,
                    x="Genome",
                    y="GC Content (%)",
                    title="Genome GC Comparison",
                    color="Genome"
                )
                st.plotly_chart(fig_comp, use_container_width=True)
        else:
            st.info("Upload a multi-FASTA file with multiple records to compare genomes.")

        # 9. Download Analysis Report
        st.divider()
        st.header("9. Download Analysis Report")

        orf_count_str = (
            str(len(st.session_state["orf_results"]))
            if ("orf_results" in st.session_state and st.session_state.get("orf_seq_id") == selected_record.id)
            else "Not executed"
        )

        report = f"""==================================================
BIOSEQ ANALYZER V2 - GENOME ANALYSIS REPORT
==================================================

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Sequence ID: {selected_record.id}
Sequence Length: {len(sequence):,} bp

Nucleotide Composition:
  A: {counts['A']:,}
  T: {counts['T']:,}
  G: {counts['G']:,}
  C: {counts['C']:,}
  N: {counts['N']:,}

GC Content: {calculate_gc(sequence):.2f}%
AT Content: {calculate_at(sequence):.2f}%
Detected ORFs: {orf_count_str}

Reverse Complement:
{reverse_seq}

Original Sequence:
{sequence}

--------------------------------------------------
Note:
ORF predictions are computational candidates.
AMR and plasmid detection are not included in this build.
Developed by Nilay Patel
==================================================
"""

        st.download_button(
            "Download Complete Report (.txt)",
            report,
            file_name=f"{selected_record.id}_BioSeq_V2_Report.txt",
            mime="text/plain"
        )

        st.success("Analysis ready.")

# Footer
st.divider()
st.markdown("""
**BioSeq Analyzer V2**  
Developed using Python, Streamlit, Biopython, Pandas, and Plotly.  
*Developed by Nilay Patel*
""")


# ---------------- FOOTER ---------------- #
st.markdown("---")
st.markdown(
    """
    <style>
    .footer {
        text-align: center;
        padding: 15px 0;
        color: #888888;
        font-size: 14px;
    }
    .footer a {
        color: #4CAF50;
        text-decoration: none;
        font-weight: 500;
    }
    .footer a:hover {
        text-decoration: underline;
    }
    </style>
    <div class="footer">
        <p>🧬 <strong>BioSeq Analyzer V2</strong> | Advanced Genome Analysis Platform</p>
        <p>Built with Python, Streamlit, Biopython, Pandas & Plotly</p>
        <p>Developed by <strong>Nilay Patel</strong> &copy; 2026 | All Rights Reserved</p>
    </div>
    """,
    unsafe_allow_html=True
)