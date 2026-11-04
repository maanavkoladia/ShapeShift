"""Deterministic, deduplicated GEMMs. Categories may overlap deliberately."""
from dataclasses import dataclass, field


@dataclass
class Workload:
    m: int
    k: int
    n: int
    categories: set = field(default_factory=set)
    labels: set = field(default_factory=set)


def workloads():
    cases = {}

    def add(m, k, n, category, label=""):
        w = cases.setdefault((m, k, n), Workload(m, k, n))
        w.categories.add(category)
        if label:
            w.labels.add(label)

    squares = [1,2,4,8,16,24,31,32,33,48,63,64,65,80,96,127,128,129,
               191,192,193,197,255,256,257,384,512,768,1024]
    for d in squares:
        for k in [64,128,256,512,768,1024]:
            add(d,k,d,"square")
    for large in [512,1024]:
        for small in [8,16,32,48,64]:
            for k in [64,128,256,512,768]:
                add(large,k,small,"skinny")
                add(small,k,large,"wide")
    irregular = [7,12,20,27,31,33,49,63,65,71,96,127,129,196,197,224,255,257]
    for m in irregular:
        for n in irregular:
            for k in [64,256,768]:
                add(m,k,n,"irregular")
    dnn = [
        (197,768,768,"ViT-like projection"),
        (197,768,2304,"ViT-like QKV"),
        (197,768,3072,"ViT-like MLP expand"),
        (197,3072,768,"ViT-like MLP contract"),
        (197,64,197,"ViT-like attention scores"),
        (128,768,768,"BERT-like projection"),
        (128,768,2304,"BERT-like QKV"),
        (128,768,3072,"BERT-like MLP expand"),
        (128,3072,768,"BERT-like MLP contract"),
        (128,64,128,"BERT-like attention scores"),
        (12544,147,64,"CNN stem-like"),
        (3136,576,64,"CNN spatial 56x56"),
        (3136,64,256,"CNN pointwise 56x56"),
        (784,1152,128,"CNN spatial 28x28"),
        (784,128,512,"CNN pointwise 28x28"),
        (196,2304,256,"CNN spatial 14x14"),
        (196,256,1024,"CNN pointwise 14x14"),
        (49,4608,512,"CNN spatial 7x7"),
        (49,512,2048,"CNN pointwise 7x7"),
    ]
    for m,k,n,label in dnn:
        add(m,k,n,"realistic",label)
    # All points, no interpolation. The extra K axis probes the true row mapping.
    for k in [64,256,768]:
        for m in range(1,129):
            for n in range(1,129):
                add(m,k,n,"boundary")
    edges = [1,2,4,8,16,31,32,33,48,63,64,65,96,127,128,129,
             191,192,193,255,256,257]
    for k in edges:
        for m,n in [(1,64),(32,64),(64,64),(128,64),(128,32),(128,128),(197,197)]:
            add(m,k,n,"k_boundary")
    for edge in [64,128,192,256]:
        for d in [edge-1,edge,edge+1]:
            add(128,64,d,"n_boundary")
            add(d,64,64,"m_boundary")
    return [cases[key] for key in sorted(cases)]
