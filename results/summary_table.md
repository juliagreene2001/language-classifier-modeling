# Results summary

## Macro-F1 by tokenizer and arm (mean over seeds)

|                          |   shared |   tuned |
|:-------------------------|---------:|--------:|
| ('bpe', 'dense')         |   0.9121 |  0.9124 |
| ('bpe', 'sparse')        |   0.8962 |  0.89   |
| ('byte', 'dense')        |   0.8681 |  0.8686 |
| ('byte', 'sparse')       |   0.8399 |  0.8392 |
| ('char_ngram', 'dense')  |   0.8885 |  0.8899 |
| ('char_ngram', 'sparse') |   0.88   |  0.8945 |
| ('unigram', 'dense')     |   0.909  |  0.9093 |
| ('unigram', 'sparse')    |   0.8986 |  0.8933 |

## Within-cluster macro-F1 by tokenizer (mean over arm/seed)

|                          |   east_slavic |   indo_aryan |   romance |   scandinavian_uralic |   sinitic |   turkic_kipchak |   turkic_oghuz |
|:-------------------------|--------------:|-------------:|----------:|----------------------:|----------:|-----------------:|---------------:|
| ('bpe', 'dense')         |        0.9249 |       0.9903 |    0.7995 |                0.9213 |    0.9169 |           0.9944 |         0.9511 |
| ('bpe', 'sparse')        |        0.9132 |       0.9828 |    0.7572 |                0.8899 |    0.9016 |           0.9814 |         0.9244 |
| ('byte', 'dense')        |        0.9074 |       0.9614 |    0.7321 |                0.8939 |    0.7862 |           0.9914 |         0.9528 |
| ('byte', 'sparse')       |        0.8735 |       0.9572 |    0.6669 |                0.8637 |    0.7706 |           0.9794 |         0.9417 |
| ('char_ngram', 'dense')  |        0.8597 |       0.9453 |    0.8328 |                0.9062 |    0.9066 |           0.9547 |         0.8886 |
| ('char_ngram', 'sparse') |        0.8394 |       0.9305 |    0.8224 |                0.9039 |    0.8915 |           0.9592 |         0.8952 |
| ('unigram', 'dense')     |        0.9288 |       0.9917 |    0.7877 |                0.9092 |    0.9201 |           0.9906 |         0.945  |
| ('unigram', 'sparse')    |        0.9106 |       0.9842 |    0.7547 |                0.8916 |    0.9091 |           0.9856 |         0.9336 |

## Frozen-probe metrics, all methods vs. the KL-NMF baseline

| name                           | architecture   |   dim |   probe_macro_f1 |   probe_accuracy |   knn_accuracy |    nmi |    ari |   silhouette |   n_train |   n_test |   short_macro_f1 |   med_macro_f1 |   long_macro_f1 |   zero_norm_frac_train |   zero_norm_frac_test |
|:-------------------------------|:---------------|------:|-----------------:|-----------------:|---------------:|-------:|-------:|-------------:|----------:|---------:|-----------------:|---------------:|----------------:|-----------------------:|----------------------:|
| bpe_tuned_seed1                | dense          |   128 |           0.9178 |           0.918  |         0.8881 | 0.7679 | 0.5871 |       0.1039 |     44800 |     9600 |           0.8624 |         0.9325 |          0.9605 |                      0 |                     0 |
| bpe_shared_seed1               | dense          |   128 |           0.9167 |           0.9169 |         0.8848 | 0.7726 | 0.5694 |       0.1049 |     44800 |     9600 |           0.8628 |         0.9301 |          0.9591 |                      0 |                     0 |
| bpe_shared_seed0               | dense          |   128 |           0.9115 |           0.9116 |         0.8869 | 0.761  | 0.5514 |       0.1052 |     44800 |     9600 |           0.8542 |         0.9235 |          0.9589 |                      0 |                     0 |
| unigram_tuned_seed2            | dense          |   128 |           0.911  |           0.9111 |         0.8793 | 0.7546 | 0.5397 |       0.105  |     44800 |     9600 |           0.8515 |         0.9253 |          0.9585 |                      0 |                     0 |
| unigram_tuned_seed1            | dense          |   128 |           0.9109 |           0.9108 |         0.8771 | 0.7684 | 0.5505 |       0.106  |     44800 |     9600 |           0.8465 |         0.9259 |          0.9625 |                      0 |                     0 |
| bpe_tuned_seed0                | dense          |   128 |           0.9108 |           0.9108 |         0.8868 | 0.7722 | 0.5783 |       0.1042 |     44800 |     9600 |           0.852  |         0.9235 |          0.9591 |                      0 |                     0 |
| unigram_shared_seed2           | dense          |   128 |           0.9106 |           0.9106 |         0.8766 | 0.7625 | 0.5577 |       0.106  |     44800 |     9600 |           0.8509 |         0.9256 |          0.9576 |                      0 |                     0 |
| unigram_shared_seed1           | dense          |   128 |           0.9099 |           0.9099 |         0.8773 | 0.765  | 0.5828 |       0.1068 |     44800 |     9600 |           0.8442 |         0.9252 |          0.9625 |                      0 |                     0 |
| bpe_tuned_seed2                | dense          |   128 |           0.9087 |           0.9089 |         0.8838 | 0.768  | 0.5789 |       0.1059 |     44800 |     9600 |           0.8553 |         0.9173 |          0.9553 |                      0 |                     0 |
| bpe_shared_seed2               | dense          |   128 |           0.9081 |           0.9082 |         0.8809 | 0.7726 | 0.5678 |       0.1079 |     44800 |     9600 |           0.8551 |         0.9159 |          0.9553 |                      0 |                     0 |
| unigram_shared_seed0           | dense          |   128 |           0.9065 |           0.9066 |         0.8783 | 0.7563 | 0.5312 |       0.1066 |     44800 |     9600 |           0.8439 |         0.925  |          0.9532 |                      0 |                     0 |
| unigram_tuned_seed0            | dense          |   128 |           0.906  |           0.906  |         0.8811 | 0.7604 | 0.5682 |       0.106  |     44800 |     9600 |           0.8443 |         0.9232 |          0.9528 |                      0 |                     0 |
| unigram_shared_sparse_seed1    | sparse         |   128 |           0.9005 |           0.9006 |         0.8897 | 0.8199 | 0.6556 |       0.1642 |     44800 |     9600 |           0.8368 |         0.9138 |          0.953  |                      0 |                     0 |
| unigram_shared_sparse_seed0    | sparse         |   128 |           0.8982 |           0.8982 |         0.885  | 0.8177 | 0.6529 |       0.158  |     44800 |     9600 |           0.8383 |         0.9127 |          0.9463 |                      0 |                     0 |
| bpe_shared_sparse_seed1        | sparse         |   128 |           0.8975 |           0.8978 |         0.8914 | 0.7995 | 0.6212 |       0.1455 |     44800 |     9600 |           0.8358 |         0.9097 |          0.9493 |                      0 |                     0 |
| unigram_shared_sparse_seed2    | sparse         |   128 |           0.8971 |           0.8971 |         0.8859 | 0.8167 | 0.6563 |       0.1613 |     44800 |     9600 |           0.8307 |         0.915  |          0.9484 |                      0 |                     0 |
| bpe_shared_sparse_seed2        | sparse         |   128 |           0.8958 |           0.8959 |         0.8872 | 0.8155 | 0.6228 |       0.1646 |     44800 |     9600 |           0.8372 |         0.9046 |          0.9469 |                      0 |                     0 |
| bpe_shared_sparse_seed0        | sparse         |   128 |           0.8953 |           0.8954 |         0.8884 | 0.8117 | 0.654  |       0.1512 |     44800 |     9600 |           0.8315 |         0.9092 |          0.9475 |                      0 |                     0 |
| char_ngram_tuned_sparse_seed0  | sparse         |   128 |           0.8952 |           0.8954 |         0.8754 | 0.8317 | 0.7043 |       0.1671 |     44800 |     9600 |           0.8097 |         0.9241 |          0.9565 |                      0 |                     0 |
| char_ngram_tuned_sparse_seed2  | sparse         |   128 |           0.8943 |           0.8946 |         0.8693 | 0.8294 | 0.6898 |       0.1703 |     44800 |     9600 |           0.8025 |         0.9253 |          0.9595 |                      0 |                     0 |
| char_ngram_tuned_seed2         | dense          |   128 |           0.8942 |           0.8944 |         0.8566 | 0.7693 | 0.5592 |       0.0886 |     44800 |     9600 |           0.804  |         0.9218 |          0.961  |                      0 |                     0 |
| char_ngram_tuned_sparse_seed1  | sparse         |   128 |           0.8939 |           0.8942 |         0.8784 | 0.8227 | 0.6849 |       0.1829 |     44800 |     9600 |           0.8064 |         0.9166 |          0.9626 |                      0 |                     0 |
| bpe_tuned_sparse_seed1         | sparse         |   128 |           0.8939 |           0.894  |         0.8751 | 0.8045 | 0.6034 |       0.1304 |     44800 |     9600 |           0.8368 |         0.9006 |          0.9467 |                      0 |                     0 |
| unigram_tuned_sparse_seed0     | sparse         |   128 |           0.8937 |           0.8938 |         0.8742 | 0.8049 | 0.6253 |       0.1374 |     44800 |     9600 |           0.8248 |         0.9166 |          0.9436 |                      0 |                     0 |
| unigram_tuned_sparse_seed2     | sparse         |   128 |           0.8933 |           0.8934 |         0.8762 | 0.8153 | 0.6644 |       0.1453 |     44800 |     9600 |           0.8328 |         0.9085 |          0.9413 |                      0 |                     0 |
| char_ngram_shared_seed2        | dense          |   128 |           0.8931 |           0.8933 |         0.8473 | 0.7221 | 0.449  |       0.0605 |     44800 |     9600 |           0.8014 |         0.9204 |          0.9619 |                      0 |                     0 |
| unigram_tuned_sparse_seed1     | sparse         |   128 |           0.8928 |           0.8928 |         0.8759 | 0.8028 | 0.6207 |       0.1443 |     44800 |     9600 |           0.8348 |         0.8986 |          0.9469 |                      0 |                     0 |
| bpe_tuned_sparse_seed2         | sparse         |   128 |           0.8923 |           0.8926 |         0.8722 | 0.7988 | 0.6225 |       0.1294 |     44800 |     9600 |           0.8306 |         0.9053 |          0.942  |                      0 |                     0 |
| char_ngram_tuned_seed0         | dense          |   128 |           0.8885 |           0.8884 |         0.8582 | 0.7527 | 0.5255 |       0.075  |     44800 |     9600 |           0.7968 |         0.9179 |          0.9558 |                      0 |                     0 |
| char_ngram_shared_seed1        | dense          |   128 |           0.887  |           0.8872 |         0.8401 | 0.7227 | 0.4745 |       0.0531 |     44800 |     9600 |           0.792  |         0.9174 |          0.9568 |                      0 |                     0 |
| char_ngram_tuned_seed1         | dense          |   128 |           0.8869 |           0.8871 |         0.8562 | 0.7468 | 0.5302 |       0.0809 |     44800 |     9600 |           0.7935 |         0.9181 |          0.9547 |                      0 |                     0 |
| char_ngram_shared_seed0        | dense          |   128 |           0.8853 |           0.8853 |         0.8484 | 0.7181 | 0.4503 |       0.0462 |     44800 |     9600 |           0.7923 |         0.914  |          0.9542 |                      0 |                     0 |
| bpe_tuned_sparse_seed0         | sparse         |   128 |           0.884  |           0.8843 |         0.8685 | 0.7992 | 0.621  |       0.1322 |     44800 |     9600 |           0.8271 |         0.8913 |          0.9348 |                      0 |                     0 |
| char_ngram_shared_sparse_seed1 | sparse         |   128 |           0.8825 |           0.8827 |         0.8641 | 0.8161 | 0.6674 |       0.2065 |     44800 |     9600 |           0.7892 |         0.9131 |          0.9499 |                      0 |                     0 |
| char_ngram_shared_sparse_seed2 | sparse         |   128 |           0.8798 |           0.8799 |         0.8646 | 0.8187 | 0.6769 |       0.206  |     44800 |     9600 |           0.7933 |         0.9011 |          0.9491 |                      0 |                     0 |
| char_ngram_shared_sparse_seed0 | sparse         |   128 |           0.8777 |           0.8779 |         0.8638 | 0.811  | 0.6441 |       0.2125 |     44800 |     9600 |           0.7853 |         0.9096 |          0.943  |                      0 |                     0 |
| byte_tuned_seed0               | dense          |   128 |           0.869  |           0.8691 |         0.7852 | 0.6707 | 0.4553 |       0.0921 |     44800 |     9600 |           0.8077 |         0.8801 |          0.9205 |                      0 |                     0 |
| byte_tuned_seed1               | dense          |   128 |           0.8689 |           0.8689 |         0.7866 | 0.6572 | 0.4341 |       0.0906 |     44800 |     9600 |           0.8046 |         0.8832 |          0.9205 |                      0 |                     0 |
| byte_shared_seed2              | dense          |   128 |           0.8687 |           0.8686 |         0.7751 | 0.6532 | 0.4331 |       0.0763 |     44800 |     9600 |           0.8059 |         0.8816 |          0.92   |                      0 |                     0 |
| byte_shared_seed0              | dense          |   128 |           0.8681 |           0.8681 |         0.7769 | 0.6434 | 0.4147 |       0.0775 |     44800 |     9600 |           0.806  |         0.8796 |          0.9201 |                      0 |                     0 |
| byte_tuned_seed2               | dense          |   128 |           0.868  |           0.868  |         0.786  | 0.6535 | 0.4367 |       0.0932 |     44800 |     9600 |           0.8052 |         0.8803 |          0.9198 |                      0 |                     0 |
| byte_shared_seed1              | dense          |   128 |           0.8674 |           0.8675 |         0.7746 | 0.653  | 0.4001 |       0.0729 |     44800 |     9600 |           0.8026 |         0.8808 |          0.9204 |                      0 |                     0 |
| byte_nmf                       | nmf            |   128 |           0.8558 |           0.8557 |         0.7607 | 0.6212 | 0.4166 |       0.125  |     44800 |     9600 |           0.7851 |         0.8722 |          0.9119 |                      0 |                     0 |
| unigram_nmf                    | nmf            |   128 |           0.8469 |           0.8473 |         0.8088 | 0.6992 | 0.4739 |       0.2281 |     44800 |     9600 |           0.7555 |         0.8615 |          0.9269 |                      0 |                     0 |
| byte_tuned_sparse_seed1        | sparse         |   128 |           0.8437 |           0.8439 |         0.7898 | 0.6985 | 0.483  |       0.1161 |     44800 |     9600 |           0.7738 |         0.8564 |          0.9027 |                      0 |                     0 |
| byte_shared_sparse_seed2       | sparse         |   128 |           0.842  |           0.8422 |         0.7899 | 0.7194 | 0.5135 |       0.1144 |     44800 |     9600 |           0.7737 |         0.8526 |          0.9022 |                      0 |                     0 |
| byte_tuned_sparse_seed2        | sparse         |   128 |           0.8401 |           0.8403 |         0.789  | 0.698  | 0.4938 |       0.1022 |     44800 |     9600 |           0.7733 |         0.854  |          0.8952 |                      0 |                     0 |
| byte_shared_sparse_seed0       | sparse         |   128 |           0.8398 |           0.8401 |         0.7942 | 0.7144 | 0.5181 |       0.1166 |     44800 |     9600 |           0.7655 |         0.8533 |          0.9023 |                      0 |                     0 |
| byte_shared_sparse_seed1       | sparse         |   128 |           0.8379 |           0.8381 |         0.7907 | 0.7127 | 0.4738 |       0.1183 |     44800 |     9600 |           0.7625 |         0.8529 |          0.9005 |                      0 |                     0 |
| bpe_nmf                        | nmf            |   128 |           0.8375 |           0.8383 |         0.7905 | 0.6754 | 0.4534 |       0.2143 |     44800 |     9600 |           0.768  |         0.8492 |          0.897  |                      0 |                     0 |
| byte_tuned_sparse_seed0        | sparse         |   128 |           0.8338 |           0.8344 |         0.7885 | 0.6937 | 0.5028 |       0.1161 |     44800 |     9600 |           0.7604 |         0.8547 |          0.8894 |                      0 |                     0 |
| char_ngram_nmf                 | nmf            |   128 |           0.7836 |           0.785  |         0.7171 | 0.5967 | 0.2365 |       0.0298 |     44800 |     9600 |           0.6775 |         0.8092 |          0.8683 |                      0 |                     0 |

## Pairwise significance (paired bootstrap)

| architecture   | scope               | method_a                       | method_b                       |   observed_diff |   ci_low |   ci_high |   p_value |   n_bootstrap |    n |   p_value_holm |
|:---------------|:--------------------|:-------------------------------|:-------------------------------|----------------:|---------:|----------:|----------:|--------------:|-----:|---------------:|
| dense          | overall             | byte_shared_seed0              | byte_tuned_seed0               |         -0.0009 |  -0.0026 |    0.0007 |    0.2614 |         10000 | 9600 |         0.7841 |
| dense          | romance             | byte_shared_seed0              | byte_tuned_seed0               |          0.0011 |  -0.0016 |    0.0039 |    0.375  |         10000 | 1800 |         0.7499 |
| dense          | east_slavic         | byte_shared_seed0              | byte_tuned_seed0               |          0.0011 |  -0      |    0.0034 |    0.4889 |         10000 |  900 |         1      |
| dense          | indo_aryan          | byte_shared_seed0              | byte_tuned_seed0               |         -0.0033 |  -0.0083 |    0      |    0.2191 |         10000 |  600 |         1      |
| dense          | turkic_oghuz        | byte_shared_seed0              | byte_tuned_seed0               |         -0      |  -0.005  |    0.005  |    0.8953 |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | byte_shared_seed0              | byte_tuned_seed0               |          0      |   0      |    0      |    1      |         10000 |  600 |         1      |
| dense          | sinitic             | byte_shared_seed0              | byte_tuned_seed0               |          0      |   0      |    0      |    1      |         10000 |  900 |         1      |
| dense          | scandinavian_uralic | byte_shared_seed0              | byte_tuned_seed0               |          0.0025 |   0      |    0.0058 |    0.1073 |         10000 | 1200 |         1      |
| dense          | overall             | byte_tuned_seed0               | byte_nmf                       |          0.0133 |   0.0089 |    0.0176 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | byte_tuned_seed0               | byte_nmf                       |          0.0436 |   0.0296 |    0.0581 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | byte_tuned_seed0               | byte_nmf                       |         -0.0023 |  -0.0122 |    0.0077 |    0.6074 |         10000 |  900 |         1      |
| dense          | indo_aryan          | byte_tuned_seed0               | byte_nmf                       |         -0.0017 |  -0.0133 |    0.0083 |    0.7172 |         10000 |  600 |         1      |
| dense          | turkic_oghuz        | byte_tuned_seed0               | byte_nmf                       |          0      |  -0.0117 |    0.0117 |    0.9699 |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | byte_tuned_seed0               | byte_nmf                       |          0.0017 |  -0.0033 |    0.0067 |    0.6689 |         10000 |  600 |         1      |
| dense          | sinitic             | byte_tuned_seed0               | byte_nmf                       |          0.0231 |   0.0035 |    0.0436 |    0.024  |         10000 |  900 |         0.288  |
| dense          | scandinavian_uralic | byte_tuned_seed0               | byte_nmf                       |          0.0025 |  -0.0079 |    0.0127 |    0.6544 |         10000 | 1200 |         1      |
| dense          | overall             | bpe_shared_seed0               | bpe_tuned_seed0                |          0.0007 |  -0.0007 |    0.0021 |    0.3019 |         10000 | 9600 |         0.7841 |
| dense          | romance             | bpe_shared_seed0               | bpe_tuned_seed0                |          0.0034 |  -0.0006 |    0.0077 |    0.1033 |         10000 | 1800 |         0.3984 |
| dense          | east_slavic         | bpe_shared_seed0               | bpe_tuned_seed0                |          0.0011 |  -0.0022 |    0.0055 |    0.5227 |         10000 |  900 |         1      |
| dense          | indo_aryan          | bpe_shared_seed0               | bpe_tuned_seed0                |          0      |   0      |    0      |    1      |         10000 |  600 |         1      |
| dense          | turkic_oghuz        | bpe_shared_seed0               | bpe_tuned_seed0                |          0      |  -0.005  |    0.005  |    1      |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | bpe_shared_seed0               | bpe_tuned_seed0                |          0      |   0      |    0      |    1      |         10000 |  600 |         1      |
| dense          | sinitic             | bpe_shared_seed0               | bpe_tuned_seed0                |          0.0032 |  -0.0036 |    0.0102 |    0.4232 |         10000 |  900 |         1      |
| dense          | scandinavian_uralic | bpe_shared_seed0               | bpe_tuned_seed0                |         -0.0009 |  -0.0043 |    0.0025 |    0.5786 |         10000 | 1200 |         1      |
| dense          | overall             | bpe_tuned_seed0                | bpe_nmf                        |          0.0733 |   0.0663 |    0.0804 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | bpe_tuned_seed0                | bpe_nmf                        |          0.1133 |   0.0914 |    0.1359 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | bpe_tuned_seed0                | bpe_nmf                        |          0.1294 |   0.1032 |    0.1568 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | indo_aryan          | bpe_tuned_seed0                | bpe_nmf                        |          0.0467 |   0.03   |    0.0652 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_oghuz        | bpe_tuned_seed0                | bpe_nmf                        |          0.1151 |   0.0867 |    0.1467 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_kipchak      | bpe_tuned_seed0                | bpe_nmf                        |          0.0267 |   0.0133 |    0.0417 |    0.0005 |         10000 |  600 |         0.006  |
| dense          | sinitic             | bpe_tuned_seed0                | bpe_nmf                        |          0.0677 |   0.0444 |    0.0914 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | scandinavian_uralic | bpe_tuned_seed0                | bpe_nmf                        |          0.046  |   0.0268 |    0.0659 |    0.0001 |         10000 | 1200 |         0.002  |
| dense          | overall             | unigram_shared_seed0           | unigram_tuned_seed0            |          0.0005 |  -0.001  |    0.002  |    0.5123 |         10000 | 9600 |         0.7841 |
| dense          | romance             | unigram_shared_seed0           | unigram_tuned_seed0            |          0.0021 |  -0.0028 |    0.007  |    0.4104 |         10000 | 1800 |         0.7499 |
| dense          | east_slavic         | unigram_shared_seed0           | unigram_tuned_seed0            |         -0.0012 |  -0.0057 |    0.0034 |    0.55   |         10000 |  900 |         1      |
| dense          | indo_aryan          | unigram_shared_seed0           | unigram_tuned_seed0            |          0      |   0      |    0      |    1      |         10000 |  600 |         1      |
| dense          | turkic_oghuz        | unigram_shared_seed0           | unigram_tuned_seed0            |          0.0033 |   0      |    0.0083 |    0.2394 |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | unigram_shared_seed0           | unigram_tuned_seed0            |          0      |   0      |    0      |    1      |         10000 |  600 |         1      |
| dense          | sinitic             | unigram_shared_seed0           | unigram_tuned_seed0            |         -0.0032 |  -0.0086 |    0.0012 |    0.2339 |         10000 |  900 |         1      |
| dense          | scandinavian_uralic | unigram_shared_seed0           | unigram_tuned_seed0            |         -0.0058 |  -0.0108 |   -0.0016 |    0.0228 |         10000 | 1200 |         0.3648 |
| dense          | overall             | unigram_tuned_seed0            | unigram_nmf                    |          0.0591 |   0.0522 |    0.0659 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | unigram_tuned_seed0            | unigram_nmf                    |          0.1094 |   0.0863 |    0.1318 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | unigram_tuned_seed0            | unigram_nmf                    |          0.0931 |   0.0676 |    0.1186 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | indo_aryan          | unigram_tuned_seed0            | unigram_nmf                    |          0.0417 |   0.025  |    0.06   |    0.0002 |         10000 |  600 |         0.0026 |
| dense          | turkic_oghuz        | unigram_tuned_seed0            | unigram_nmf                    |          0.0317 |   0.0083 |    0.0567 |    0.0096 |         10000 |  600 |         0.1152 |
| dense          | turkic_kipchak      | unigram_tuned_seed0            | unigram_nmf                    |          0.0333 |   0.0183 |    0.05   |    0.0002 |         10000 |  600 |         0.0034 |
| dense          | sinitic             | unigram_tuned_seed0            | unigram_nmf                    |          0.0232 |   0.0039 |    0.0433 |    0.0243 |         10000 |  900 |         0.288  |
| dense          | scandinavian_uralic | unigram_tuned_seed0            | unigram_nmf                    |          0.023  |   0.0046 |    0.0414 |    0.0146 |         10000 | 1200 |         0.2628 |
| dense          | overall             | char_ngram_shared_seed0        | char_ngram_tuned_seed0         |         -0.0032 |  -0.0053 |   -0.0011 |    0.0031 |         10000 | 9600 |         0.0186 |
| dense          | romance             | char_ngram_shared_seed0        | char_ngram_tuned_seed0         |         -0.0099 |  -0.0163 |   -0.0036 |    0.0029 |         10000 | 1800 |         0.0208 |
| dense          | east_slavic         | char_ngram_shared_seed0        | char_ngram_tuned_seed0         |         -0.0056 |  -0.0136 |    0.0022 |    0.1587 |         10000 |  900 |         1      |
| dense          | indo_aryan          | char_ngram_shared_seed0        | char_ngram_tuned_seed0         |         -0.0033 |  -0.0083 |    0      |    0.2201 |         10000 |  600 |         1      |
| dense          | turkic_oghuz        | char_ngram_shared_seed0        | char_ngram_tuned_seed0         |          0      |  -0.005  |    0.005  |    1      |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | char_ngram_shared_seed0        | char_ngram_tuned_seed0         |         -0.005  |  -0.0117 |    0      |    0.1001 |         10000 |  600 |         1      |
| dense          | sinitic             | char_ngram_shared_seed0        | char_ngram_tuned_seed0         |         -0.0023 |  -0.0089 |    0.0033 |    0.4031 |         10000 |  900 |         1      |
| dense          | scandinavian_uralic | char_ngram_shared_seed0        | char_ngram_tuned_seed0         |          0      |  -0.0058 |    0.0058 |    0.9821 |         10000 | 1200 |         1      |
| dense          | overall             | char_ngram_tuned_seed0         | char_ngram_nmf                 |          0.1049 |   0.097  |    0.1127 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | char_ngram_tuned_seed0         | char_ngram_nmf                 |          0.1651 |   0.1423 |    0.1882 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | char_ngram_tuned_seed0         | char_ngram_nmf                 |          0.1918 |   0.1588 |    0.2257 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | indo_aryan          | char_ngram_tuned_seed0         | char_ngram_nmf                 |          0.0784 |   0.0517 |    0.1067 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_oghuz        | char_ngram_tuned_seed0         | char_ngram_nmf                 |          0.0601 |   0.0283 |    0.0919 |    0.0003 |         10000 |  600 |         0.0045 |
| dense          | turkic_kipchak      | char_ngram_tuned_seed0         | char_ngram_nmf                 |          0.1553 |   0.1234 |    0.1875 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | sinitic             | char_ngram_tuned_seed0         | char_ngram_nmf                 |          0.0457 |   0.0244 |    0.0673 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | scandinavian_uralic | char_ngram_tuned_seed0         | char_ngram_nmf                 |          0.063  |   0.0423 |    0.0845 |    0.0001 |         10000 | 1200 |         0.002  |
| dense          | overall             | byte_shared_seed0              | bpe_shared_seed0               |         -0.0434 |  -0.0502 |   -0.0365 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | byte_shared_seed0              | bpe_shared_seed0               |         -0.0656 |  -0.0881 |   -0.0427 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | byte_shared_seed0              | bpe_shared_seed0               |         -0.0235 |  -0.0422 |   -0.0049 |    0.0135 |         10000 |  900 |         0.1397 |
| dense          | indo_aryan          | byte_shared_seed0              | bpe_shared_seed0               |         -0.03   |  -0.0467 |   -0.015  |    0.0006 |         10000 |  600 |         0.0066 |
| dense          | turkic_oghuz        | byte_shared_seed0              | bpe_shared_seed0               |         -0      |  -0.0183 |    0.0167 |    0.9732 |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | byte_shared_seed0              | bpe_shared_seed0               |         -0.005  |  -0.0133 |    0.0017 |    0.2372 |         10000 |  600 |         1      |
| dense          | sinitic             | byte_shared_seed0              | bpe_shared_seed0               |         -0.1348 |  -0.1631 |   -0.1064 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | scandinavian_uralic | byte_shared_seed0              | bpe_shared_seed0               |         -0.0177 |  -0.0355 |   -0.0003 |    0.0476 |         10000 | 1200 |         0.7139 |
| dense          | overall             | byte_shared_seed0              | unigram_shared_seed0           |         -0.0384 |  -0.0453 |   -0.0317 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | byte_shared_seed0              | unigram_shared_seed0           |         -0.0468 |  -0.069  |   -0.0253 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | byte_shared_seed0              | unigram_shared_seed0           |         -0.0165 |  -0.0365 |    0.0033 |    0.1006 |         10000 |  900 |         0.8047 |
| dense          | indo_aryan          | byte_shared_seed0              | unigram_shared_seed0           |         -0.0317 |  -0.0467 |   -0.0183 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_oghuz        | byte_shared_seed0              | unigram_shared_seed0           |          0.0083 |  -0.0083 |    0.025  |    0.3648 |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | byte_shared_seed0              | unigram_shared_seed0           |         -0.0033 |  -0.0117 |    0.005  |    0.5258 |         10000 |  600 |         1      |
| dense          | sinitic             | byte_shared_seed0              | unigram_shared_seed0           |         -0.1315 |  -0.1599 |   -0.1039 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | scandinavian_uralic | byte_shared_seed0              | unigram_shared_seed0           |         -0.0011 |  -0.0201 |    0.0182 |    0.9005 |         10000 | 1200 |         1      |
| dense          | overall             | byte_shared_seed0              | char_ngram_shared_seed0        |         -0.0172 |  -0.0251 |   -0.0092 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | byte_shared_seed0              | char_ngram_shared_seed0        |         -0.0881 |  -0.1133 |   -0.0633 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | byte_shared_seed0              | char_ngram_shared_seed0        |          0.0496 |   0.022  |    0.0768 |    0.0006 |         10000 |  900 |         0.0078 |
| dense          | indo_aryan          | byte_shared_seed0              | char_ngram_shared_seed0        |          0.02   |  -0.005  |    0.045  |    0.1152 |         10000 |  600 |         0.9224 |
| dense          | turkic_oghuz        | byte_shared_seed0              | char_ngram_shared_seed0        |          0.0617 |   0.0367 |    0.0867 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_kipchak      | byte_shared_seed0              | char_ngram_shared_seed0        |          0.035  |   0.0183 |    0.0533 |    0.0003 |         10000 |  600 |         0.0045 |
| dense          | sinitic             | byte_shared_seed0              | char_ngram_shared_seed0        |         -0.1195 |  -0.1475 |   -0.0919 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | scandinavian_uralic | byte_shared_seed0              | char_ngram_shared_seed0        |         -0.0043 |  -0.0258 |    0.0176 |    0.6914 |         10000 | 1200 |         1      |
| dense          | overall             | bpe_shared_seed0               | unigram_shared_seed0           |          0.0051 |  -0.0008 |    0.0109 |    0.0886 |         10000 | 9600 |         0.443  |
| dense          | romance             | bpe_shared_seed0               | unigram_shared_seed0           |          0.0188 |  -0.0018 |    0.0395 |    0.0757 |         10000 | 1800 |         0.3785 |
| dense          | east_slavic         | bpe_shared_seed0               | unigram_shared_seed0           |          0.0069 |  -0.0095 |    0.0228 |    0.3794 |         10000 |  900 |         1      |
| dense          | indo_aryan          | bpe_shared_seed0               | unigram_shared_seed0           |         -0.0017 |  -0.0083 |    0.0033 |    0.7203 |         10000 |  600 |         1      |
| dense          | turkic_oghuz        | bpe_shared_seed0               | unigram_shared_seed0           |          0.0083 |  -0.0083 |    0.025  |    0.3523 |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | bpe_shared_seed0               | unigram_shared_seed0           |          0.0017 |  -0.0033 |    0.0067 |    0.6654 |         10000 |  600 |         1      |
| dense          | sinitic             | bpe_shared_seed0               | unigram_shared_seed0           |          0.0033 |  -0.0143 |    0.0205 |    0.7037 |         10000 |  900 |         1      |
| dense          | scandinavian_uralic | bpe_shared_seed0               | unigram_shared_seed0           |          0.0166 |  -0.0009 |    0.0346 |    0.0683 |         10000 | 1200 |         0.9561 |
| dense          | overall             | bpe_shared_seed0               | char_ngram_shared_seed0        |          0.0262 |   0.0193 |    0.0333 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | bpe_shared_seed0               | char_ngram_shared_seed0        |         -0.0225 |  -0.0444 |   -0.0006 |    0.0437 |         10000 | 1800 |         0.2622 |
| dense          | east_slavic         | bpe_shared_seed0               | char_ngram_shared_seed0        |          0.0731 |   0.0467 |    0.101  |    0.0001 |         10000 |  900 |         0.002  |
| dense          | indo_aryan          | bpe_shared_seed0               | char_ngram_shared_seed0        |          0.05   |   0.03   |    0.0701 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_oghuz        | bpe_shared_seed0               | char_ngram_shared_seed0        |          0.0617 |   0.035  |    0.0884 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_kipchak      | bpe_shared_seed0               | char_ngram_shared_seed0        |          0.04   |   0.025  |    0.0567 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | sinitic             | bpe_shared_seed0               | char_ngram_shared_seed0        |          0.0153 |  -0.0025 |    0.0333 |    0.0947 |         10000 |  900 |         0.9469 |
| dense          | scandinavian_uralic | bpe_shared_seed0               | char_ngram_shared_seed0        |          0.0134 |  -0.0059 |    0.0334 |    0.1835 |         10000 | 1200 |         1      |
| dense          | overall             | unigram_shared_seed0           | char_ngram_shared_seed0        |          0.0212 |   0.0142 |    0.0282 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | unigram_shared_seed0           | char_ngram_shared_seed0        |         -0.0414 |  -0.0645 |   -0.0185 |    0.0002 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | unigram_shared_seed0           | char_ngram_shared_seed0        |          0.0661 |   0.0396 |    0.0923 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | indo_aryan          | unigram_shared_seed0           | char_ngram_shared_seed0        |          0.0517 |   0.0317 |    0.0718 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_oghuz        | unigram_shared_seed0           | char_ngram_shared_seed0        |          0.0533 |   0.0267 |    0.08   |    0.0003 |         10000 |  600 |         0.0045 |
| dense          | turkic_kipchak      | unigram_shared_seed0           | char_ngram_shared_seed0        |          0.0383 |   0.0233 |    0.055  |    0.0001 |         10000 |  600 |         0.002  |
| dense          | sinitic             | unigram_shared_seed0           | char_ngram_shared_seed0        |          0.012  |  -0.0059 |    0.0304 |    0.2011 |         10000 |  900 |         1      |
| dense          | scandinavian_uralic | unigram_shared_seed0           | char_ngram_shared_seed0        |         -0.0033 |  -0.0241 |    0.0174 |    0.7672 |         10000 | 1200 |         1      |
| dense          | overall             | byte_tuned_seed0               | bpe_tuned_seed0                |         -0.0417 |  -0.0486 |   -0.0349 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | byte_tuned_seed0               | bpe_tuned_seed0                |         -0.0633 |  -0.0861 |   -0.0409 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | byte_tuned_seed0               | bpe_tuned_seed0                |         -0.0235 |  -0.0422 |   -0.0055 |    0.0127 |         10000 |  900 |         0.1397 |
| dense          | indo_aryan          | byte_tuned_seed0               | bpe_tuned_seed0                |         -0.0267 |  -0.0417 |   -0.0133 |    0.0008 |         10000 |  600 |         0.008  |
| dense          | turkic_oghuz        | byte_tuned_seed0               | bpe_tuned_seed0                |         -0      |  -0.0167 |    0.0167 |    0.9885 |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | byte_tuned_seed0               | bpe_tuned_seed0                |         -0.005  |  -0.0133 |    0.0017 |    0.2372 |         10000 |  600 |         1      |
| dense          | sinitic             | byte_tuned_seed0               | bpe_tuned_seed0                |         -0.1316 |  -0.1602 |   -0.1032 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | scandinavian_uralic | byte_tuned_seed0               | bpe_tuned_seed0                |         -0.021  |  -0.0387 |   -0.0027 |    0.0197 |         10000 | 1200 |         0.3349 |
| dense          | overall             | byte_tuned_seed0               | unigram_tuned_seed0            |         -0.0369 |  -0.0437 |   -0.0301 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | byte_tuned_seed0               | unigram_tuned_seed0            |         -0.0458 |  -0.0683 |   -0.0239 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | byte_tuned_seed0               | unigram_tuned_seed0            |         -0.0188 |  -0.038  |    0.0003 |    0.0598 |         10000 |  900 |         0.5381 |
| dense          | indo_aryan          | byte_tuned_seed0               | unigram_tuned_seed0            |         -0.0283 |  -0.0433 |   -0.015  |    0.0002 |         10000 |  600 |         0.0026 |
| dense          | turkic_oghuz        | byte_tuned_seed0               | unigram_tuned_seed0            |          0.0117 |  -0.0067 |    0.03   |    0.2095 |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | byte_tuned_seed0               | unigram_tuned_seed0            |         -0.0033 |  -0.0117 |    0.005  |    0.5258 |         10000 |  600 |         1      |
| dense          | sinitic             | byte_tuned_seed0               | unigram_tuned_seed0            |         -0.1347 |  -0.1623 |   -0.1072 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | scandinavian_uralic | byte_tuned_seed0               | unigram_tuned_seed0            |         -0.0094 |  -0.0279 |    0.0098 |    0.3284 |         10000 | 1200 |         1      |
| dense          | overall             | byte_tuned_seed0               | char_ngram_tuned_seed0         |         -0.0194 |  -0.0274 |   -0.0114 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | byte_tuned_seed0               | char_ngram_tuned_seed0         |         -0.0992 |  -0.1244 |   -0.0739 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | byte_tuned_seed0               | char_ngram_tuned_seed0         |          0.0429 |   0.0161 |    0.0699 |    0.0022 |         10000 |  900 |         0.0264 |
| dense          | indo_aryan          | byte_tuned_seed0               | char_ngram_tuned_seed0         |          0.02   |  -0.0034 |    0.0434 |    0.1025 |         10000 |  600 |         0.9224 |
| dense          | turkic_oghuz        | byte_tuned_seed0               | char_ngram_tuned_seed0         |          0.0617 |   0.0367 |    0.0883 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_kipchak      | byte_tuned_seed0               | char_ngram_tuned_seed0         |          0.03   |   0.0133 |    0.0467 |    0.0004 |         10000 |  600 |         0.0052 |
| dense          | sinitic             | byte_tuned_seed0               | char_ngram_tuned_seed0         |         -0.1218 |  -0.1502 |   -0.0943 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | scandinavian_uralic | byte_tuned_seed0               | char_ngram_tuned_seed0         |         -0.0068 |  -0.0284 |    0.0153 |    0.5328 |         10000 | 1200 |         1      |
| dense          | overall             | bpe_tuned_seed0                | unigram_tuned_seed0            |          0.0048 |  -0.001  |    0.0107 |    0.1081 |         10000 | 9600 |         0.443  |
| dense          | romance             | bpe_tuned_seed0                | unigram_tuned_seed0            |          0.0175 |  -0.0034 |    0.0382 |    0.0996 |         10000 | 1800 |         0.3984 |
| dense          | east_slavic         | bpe_tuned_seed0                | unigram_tuned_seed0            |          0.0047 |  -0.0111 |    0.0211 |    0.5456 |         10000 |  900 |         1      |
| dense          | indo_aryan          | bpe_tuned_seed0                | unigram_tuned_seed0            |         -0.0017 |  -0.0083 |    0.0033 |    0.7203 |         10000 |  600 |         1      |
| dense          | turkic_oghuz        | bpe_tuned_seed0                | unigram_tuned_seed0            |          0.0117 |  -0.0067 |    0.03   |    0.2016 |         10000 |  600 |         1      |
| dense          | turkic_kipchak      | bpe_tuned_seed0                | unigram_tuned_seed0            |          0.0017 |  -0.0033 |    0.0067 |    0.6654 |         10000 |  600 |         1      |
| dense          | sinitic             | bpe_tuned_seed0                | unigram_tuned_seed0            |         -0.0031 |  -0.0209 |    0.0139 |    0.7371 |         10000 |  900 |         1      |
| dense          | scandinavian_uralic | bpe_tuned_seed0                | unigram_tuned_seed0            |          0.0116 |  -0.0066 |    0.0294 |    0.1993 |         10000 | 1200 |         1      |
| dense          | overall             | bpe_tuned_seed0                | char_ngram_tuned_seed0         |          0.0223 |   0.0153 |    0.0293 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | bpe_tuned_seed0                | char_ngram_tuned_seed0         |         -0.0359 |  -0.0585 |   -0.0135 |    0.0026 |         10000 | 1800 |         0.0208 |
| dense          | east_slavic         | bpe_tuned_seed0                | char_ngram_tuned_seed0         |          0.0663 |   0.0394 |    0.0933 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | indo_aryan          | bpe_tuned_seed0                | char_ngram_tuned_seed0         |          0.0467 |   0.0267 |    0.0667 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_oghuz        | bpe_tuned_seed0                | char_ngram_tuned_seed0         |          0.0617 |   0.035  |    0.0884 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_kipchak      | bpe_tuned_seed0                | char_ngram_tuned_seed0         |          0.035  |   0.0217 |    0.05   |    0.0002 |         10000 |  600 |         0.0034 |
| dense          | sinitic             | bpe_tuned_seed0                | char_ngram_tuned_seed0         |          0.0098 |  -0.0092 |    0.0285 |    0.3096 |         10000 |  900 |         1      |
| dense          | scandinavian_uralic | bpe_tuned_seed0                | char_ngram_tuned_seed0         |          0.0142 |  -0.0057 |    0.0335 |    0.1521 |         10000 | 1200 |         1      |
| dense          | overall             | unigram_tuned_seed0            | char_ngram_tuned_seed0         |          0.0175 |   0.0104 |    0.0246 |    0.0001 |         10000 | 9600 |         0.002  |
| dense          | romance             | unigram_tuned_seed0            | char_ngram_tuned_seed0         |         -0.0534 |  -0.0759 |   -0.0309 |    0.0001 |         10000 | 1800 |         0.002  |
| dense          | east_slavic         | unigram_tuned_seed0            | char_ngram_tuned_seed0         |          0.0617 |   0.0367 |    0.0876 |    0.0001 |         10000 |  900 |         0.002  |
| dense          | indo_aryan          | unigram_tuned_seed0            | char_ngram_tuned_seed0         |          0.0483 |   0.0283 |    0.0684 |    0.0001 |         10000 |  600 |         0.002  |
| dense          | turkic_oghuz        | unigram_tuned_seed0            | char_ngram_tuned_seed0         |          0.05   |   0.0234 |    0.0767 |    0.0003 |         10000 |  600 |         0.0045 |
| dense          | turkic_kipchak      | unigram_tuned_seed0            | char_ngram_tuned_seed0         |          0.0333 |   0.02   |    0.0483 |    0.0003 |         10000 |  600 |         0.0045 |
| dense          | sinitic             | unigram_tuned_seed0            | char_ngram_tuned_seed0         |          0.0129 |  -0.0051 |    0.0312 |    0.1733 |         10000 |  900 |         1      |
| dense          | scandinavian_uralic | unigram_tuned_seed0            | char_ngram_tuned_seed0         |          0.0026 |  -0.0176 |    0.0227 |    0.7941 |         10000 | 1200 |         1      |
| sparse         | overall             | byte_shared_sparse_seed0       | byte_tuned_sparse_seed0        |          0.006  |  -0.0005 |    0.0123 |    0.0713 |         10000 | 9600 |         0.2852 |
| sparse         | romance             | byte_shared_sparse_seed0       | byte_tuned_sparse_seed0        |          0.0102 |  -0.0114 |    0.0312 |    0.3468 |         10000 | 1800 |         1      |
| sparse         | east_slavic         | byte_shared_sparse_seed0       | byte_tuned_sparse_seed0        |         -0.0047 |  -0.0237 |    0.0149 |    0.62   |         10000 |  900 |         1      |
| sparse         | indo_aryan          | byte_shared_sparse_seed0       | byte_tuned_sparse_seed0        |         -0.0083 |  -0.0284 |    0.01   |    0.3749 |         10000 |  600 |         1      |
| sparse         | turkic_oghuz        | byte_shared_sparse_seed0       | byte_tuned_sparse_seed0        |         -0.0033 |  -0.02   |    0.0117 |    0.6688 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | byte_shared_sparse_seed0       | byte_tuned_sparse_seed0        |          0.0133 |  -0      |    0.0283 |    0.0703 |         10000 |  600 |         0.7732 |
| sparse         | sinitic             | byte_shared_sparse_seed0       | byte_tuned_sparse_seed0        |          0.0117 |  -0.015  |    0.0377 |    0.3716 |         10000 |  900 |         1      |
| sparse         | scandinavian_uralic | byte_shared_sparse_seed0       | byte_tuned_sparse_seed0        |          0.0146 |  -0.0023 |    0.0323 |    0.1    |         10000 | 1200 |         1      |
| sparse         | overall             | byte_tuned_sparse_seed0        | byte_nmf                       |         -0.022  |  -0.0283 |   -0.0156 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | byte_tuned_sparse_seed0        | byte_nmf                       |         -0.0327 |  -0.0538 |   -0.0114 |    0.0022 |         10000 | 1800 |         0.0132 |
| sparse         | east_slavic         | byte_tuned_sparse_seed0        | byte_nmf                       |         -0.0389 |  -0.0577 |   -0.0201 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | indo_aryan          | byte_tuned_sparse_seed0        | byte_nmf                       |         -0.0133 |  -0.0317 |    0.0033 |    0.1516 |         10000 |  600 |         1      |
| sparse         | turkic_oghuz        | byte_tuned_sparse_seed0        | byte_nmf                       |         -0.0067 |  -0.025  |    0.0117 |    0.4927 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | byte_tuned_sparse_seed0        | byte_nmf                       |         -0.0217 |  -0.0367 |   -0.0083 |    0.0054 |         10000 |  600 |         0.0864 |
| sparse         | sinitic             | byte_tuned_sparse_seed0        | byte_nmf                       |          0.0033 |  -0.0248 |    0.0316 |    0.8172 |         10000 |  900 |         1      |
| sparse         | scandinavian_uralic | byte_tuned_sparse_seed0        | byte_nmf                       |         -0.0261 |  -0.0427 |   -0.0095 |    0.0018 |         10000 | 1200 |         0.027  |
| sparse         | overall             | bpe_shared_sparse_seed0        | bpe_tuned_sparse_seed0         |          0.0113 |   0.005  |    0.0173 |    0.0009 |         10000 | 9600 |         0.0063 |
| sparse         | romance             | bpe_shared_sparse_seed0        | bpe_tuned_sparse_seed0         |          0.0084 |  -0.0132 |    0.0303 |    0.4422 |         10000 | 1800 |         1      |
| sparse         | east_slavic         | bpe_shared_sparse_seed0        | bpe_tuned_sparse_seed0         |         -0.011  |  -0.03   |    0.0076 |    0.2587 |         10000 |  900 |         1      |
| sparse         | indo_aryan          | bpe_shared_sparse_seed0        | bpe_tuned_sparse_seed0         |          0.0083 |  -0.0033 |    0.0217 |    0.1961 |         10000 |  600 |         1      |
| sparse         | turkic_oghuz        | bpe_shared_sparse_seed0        | bpe_tuned_sparse_seed0         |          0      |  -0.0233 |    0.0233 |    0.9981 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | bpe_shared_sparse_seed0        | bpe_tuned_sparse_seed0         |         -0      |  -0.0117 |    0.0117 |    0.9397 |         10000 |  600 |         1      |
| sparse         | sinitic             | bpe_shared_sparse_seed0        | bpe_tuned_sparse_seed0         |          0.0442 |   0.0247 |    0.0644 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | scandinavian_uralic | bpe_shared_sparse_seed0        | bpe_tuned_sparse_seed0         |          0.0392 |   0.02   |    0.0584 |    0.0001 |         10000 | 1200 |         0.002  |
| sparse         | overall             | bpe_tuned_sparse_seed0         | bpe_nmf                        |          0.0465 |   0.039  |    0.0539 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | bpe_tuned_sparse_seed0         | bpe_nmf                        |          0.0666 |   0.0437 |    0.09   |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | bpe_tuned_sparse_seed0         | bpe_nmf                        |          0.117  |   0.0895 |    0.1448 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | indo_aryan          | bpe_tuned_sparse_seed0         | bpe_nmf                        |          0.0317 |   0.0133 |    0.0517 |    0.0017 |         10000 |  600 |         0.0221 |
| sparse         | turkic_oghuz        | bpe_tuned_sparse_seed0         | bpe_nmf                        |          0.0817 |   0.0503 |    0.1134 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_kipchak      | bpe_tuned_sparse_seed0         | bpe_nmf                        |          0.0167 |   0.0033 |    0.0317 |    0.0218 |         10000 |  600 |         0.2898 |
| sparse         | sinitic             | bpe_tuned_sparse_seed0         | bpe_nmf                        |          0.0246 |  -0.0007 |    0.0494 |    0.0537 |         10000 |  900 |         0.5009 |
| sparse         | scandinavian_uralic | bpe_tuned_sparse_seed0         | bpe_nmf                        |          0.001  |  -0.0225 |    0.0248 |    0.9315 |         10000 | 1200 |         1      |
| sparse         | overall             | unigram_shared_sparse_seed0    | unigram_tuned_sparse_seed0     |          0.0045 |  -0.0014 |    0.0104 |    0.1365 |         10000 | 9600 |         0.4095 |
| sparse         | romance             | unigram_shared_sparse_seed0    | unigram_tuned_sparse_seed0     |          0.0096 |  -0.0117 |    0.0306 |    0.372  |         10000 | 1800 |         1      |
| sparse         | east_slavic         | unigram_shared_sparse_seed0    | unigram_tuned_sparse_seed0     |         -0.0101 |  -0.0279 |    0.0077 |    0.2745 |         10000 |  900 |         1      |
| sparse         | indo_aryan          | unigram_shared_sparse_seed0    | unigram_tuned_sparse_seed0     |          0.0083 |  -0.0017 |    0.02   |    0.1238 |         10000 |  600 |         0.9903 |
| sparse         | turkic_oghuz        | unigram_shared_sparse_seed0    | unigram_tuned_sparse_seed0     |          0.01   |  -0.0117 |    0.0333 |    0.3796 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | unigram_shared_sparse_seed0    | unigram_tuned_sparse_seed0     |          0.0067 |  -0.005  |    0.02   |    0.328  |         10000 |  600 |         1      |
| sparse         | sinitic             | unigram_shared_sparse_seed0    | unigram_tuned_sparse_seed0     |          0.0225 |   0.0033 |    0.0417 |    0.0214 |         10000 |  900 |         0.2354 |
| sparse         | scandinavian_uralic | unigram_shared_sparse_seed0    | unigram_tuned_sparse_seed0     |          0.0259 |   0.0068 |    0.0444 |    0.006  |         10000 | 1200 |         0.078  |
| sparse         | overall             | unigram_tuned_sparse_seed0     | unigram_nmf                    |          0.0468 |   0.0397 |    0.0542 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | unigram_tuned_sparse_seed0     | unigram_nmf                    |          0.0767 |   0.0525 |    0.1007 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | unigram_tuned_sparse_seed0     | unigram_nmf                    |          0.0844 |   0.0588 |    0.1094 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | indo_aryan          | unigram_tuned_sparse_seed0     | unigram_nmf                    |          0.0317 |   0.0117 |    0.0501 |    0.0017 |         10000 |  600 |         0.0221 |
| sparse         | turkic_oghuz        | unigram_tuned_sparse_seed0     | unigram_nmf                    |          0.015  |  -0.01   |    0.04   |    0.2495 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | unigram_tuned_sparse_seed0     | unigram_nmf                    |          0.0183 |   0      |    0.0367 |    0.0582 |         10000 |  600 |         0.6983 |
| sparse         | sinitic             | unigram_tuned_sparse_seed0     | unigram_nmf                    |         -0.0092 |  -0.0316 |    0.0128 |    0.4286 |         10000 |  900 |         1      |
| sparse         | scandinavian_uralic | unigram_tuned_sparse_seed0     | unigram_nmf                    |         -0.0021 |  -0.0226 |    0.0184 |    0.84   |         10000 | 1200 |         1      |
| sparse         | overall             | char_ngram_shared_sparse_seed0 | char_ngram_tuned_sparse_seed0  |         -0.0175 |  -0.0235 |   -0.0114 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | char_ngram_shared_sparse_seed0 | char_ngram_tuned_sparse_seed0  |         -0.0422 |  -0.0616 |   -0.0225 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | char_ngram_shared_sparse_seed0 | char_ngram_tuned_sparse_seed0  |         -0.0237 |  -0.0476 |    0.0002 |    0.0516 |         10000 |  900 |         0.3612 |
| sparse         | indo_aryan          | char_ngram_shared_sparse_seed0 | char_ngram_tuned_sparse_seed0  |          0.0083 |  -0.0117 |    0.03   |    0.4361 |         10000 |  600 |         1      |
| sparse         | turkic_oghuz        | char_ngram_shared_sparse_seed0 | char_ngram_tuned_sparse_seed0  |         -0.0417 |  -0.0684 |   -0.0167 |    0.0016 |         10000 |  600 |         0.0256 |
| sparse         | turkic_kipchak      | char_ngram_shared_sparse_seed0 | char_ngram_tuned_sparse_seed0  |         -0.0217 |  -0.0383 |   -0.0067 |    0.0138 |         10000 |  600 |         0.207  |
| sparse         | sinitic             | char_ngram_shared_sparse_seed0 | char_ngram_tuned_sparse_seed0  |         -0.0045 |  -0.0234 |    0.0147 |    0.6424 |         10000 |  900 |         1      |
| sparse         | scandinavian_uralic | char_ngram_shared_sparse_seed0 | char_ngram_tuned_sparse_seed0  |         -0.015  |  -0.0335 |    0.0031 |    0.1098 |         10000 | 1200 |         1      |
| sparse         | overall             | char_ngram_tuned_sparse_seed0  | char_ngram_nmf                 |          0.1116 |   0.1039 |    0.1198 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | char_ngram_tuned_sparse_seed0  | char_ngram_nmf                 |          0.1726 |   0.1497 |    0.1957 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | char_ngram_tuned_sparse_seed0  | char_ngram_nmf                 |          0.1821 |   0.1499 |    0.2167 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | indo_aryan          | char_ngram_tuned_sparse_seed0  | char_ngram_nmf                 |          0.0618 |   0.0318 |    0.0918 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_oghuz        | char_ngram_tuned_sparse_seed0  | char_ngram_nmf                 |          0.0884 |   0.0583 |    0.1201 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_kipchak      | char_ngram_tuned_sparse_seed0  | char_ngram_nmf                 |          0.1669 |   0.1355 |    0.1992 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | sinitic             | char_ngram_tuned_sparse_seed0  | char_ngram_nmf                 |          0.0367 |   0.0155 |    0.0577 |    0.0009 |         10000 |  900 |         0.0117 |
| sparse         | scandinavian_uralic | char_ngram_tuned_sparse_seed0  | char_ngram_nmf                 |          0.0747 |   0.053  |    0.0964 |    0.0001 |         10000 | 1200 |         0.002  |
| sparse         | overall             | byte_shared_sparse_seed0       | bpe_shared_sparse_seed0        |         -0.0555 |  -0.0629 |   -0.0479 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | byte_shared_sparse_seed0       | bpe_shared_sparse_seed0        |         -0.0913 |  -0.1158 |   -0.0665 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | byte_shared_sparse_seed0       | bpe_shared_sparse_seed0        |         -0.0413 |  -0.0654 |   -0.0177 |    0.0006 |         10000 |  900 |         0.006  |
| sparse         | indo_aryan          | byte_shared_sparse_seed0       | bpe_shared_sparse_seed0        |         -0.04   |  -0.06   |   -0.0217 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_oghuz        | byte_shared_sparse_seed0       | bpe_shared_sparse_seed0        |          0.0233 |   0.0017 |    0.045  |    0.0351 |         10000 |  600 |         0.4472 |
| sparse         | turkic_kipchak      | byte_shared_sparse_seed0       | bpe_shared_sparse_seed0        |         -0.005  |  -0.0183 |    0.0083 |    0.52   |         10000 |  600 |         1      |
| sparse         | sinitic             | byte_shared_sparse_seed0       | bpe_shared_sparse_seed0        |         -0.1408 |  -0.1694 |   -0.113  |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | scandinavian_uralic | byte_shared_sparse_seed0       | bpe_shared_sparse_seed0        |         -0.0292 |  -0.0493 |   -0.0083 |    0.0047 |         10000 | 1200 |         0.0658 |
| sparse         | overall             | byte_shared_sparse_seed0       | unigram_shared_sparse_seed0    |         -0.0584 |  -0.0661 |   -0.0512 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | byte_shared_sparse_seed0       | unigram_shared_sparse_seed0    |         -0.0889 |  -0.1135 |   -0.0644 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | byte_shared_sparse_seed0       | unigram_shared_sparse_seed0    |         -0.0413 |  -0.0647 |   -0.0175 |    0.0009 |         10000 |  900 |         0.0081 |
| sparse         | indo_aryan          | byte_shared_sparse_seed0       | unigram_shared_sparse_seed0    |         -0.0467 |  -0.0667 |   -0.0283 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_oghuz        | byte_shared_sparse_seed0       | unigram_shared_sparse_seed0    |          0.0083 |  -0.0133 |    0.03   |    0.4718 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | byte_shared_sparse_seed0       | unigram_shared_sparse_seed0    |         -0.005  |  -0.0183 |    0.0083 |    0.5086 |         10000 |  600 |         1      |
| sparse         | sinitic             | byte_shared_sparse_seed0       | unigram_shared_sparse_seed0    |         -0.1328 |  -0.163  |   -0.104  |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | scandinavian_uralic | byte_shared_sparse_seed0       | unigram_shared_sparse_seed0    |         -0.0243 |  -0.0458 |   -0.0033 |    0.0222 |         10000 | 1200 |         0.2664 |
| sparse         | overall             | byte_shared_sparse_seed0       | char_ngram_shared_sparse_seed0 |         -0.0379 |  -0.0463 |   -0.0296 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | byte_shared_sparse_seed0       | char_ngram_shared_sparse_seed0 |         -0.1307 |  -0.1565 |   -0.1046 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | byte_shared_sparse_seed0       | char_ngram_shared_sparse_seed0 |          0.0348 |   0.0058 |    0.0632 |    0.0188 |         10000 |  900 |         0.1504 |
| sparse         | indo_aryan          | byte_shared_sparse_seed0       | char_ngram_shared_sparse_seed0 |          0.0083 |  -0.0167 |    0.0333 |    0.535  |         10000 |  600 |         1      |
| sparse         | turkic_oghuz        | byte_shared_sparse_seed0       | char_ngram_shared_sparse_seed0 |          0.065  |   0.0367 |    0.0935 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_kipchak      | byte_shared_sparse_seed0       | char_ngram_shared_sparse_seed0 |          0.03   |   0.01   |    0.05   |    0.0036 |         10000 |  600 |         0.0612 |
| sparse         | sinitic             | byte_shared_sparse_seed0       | char_ngram_shared_sparse_seed0 |         -0.1163 |  -0.1453 |   -0.0878 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | scandinavian_uralic | byte_shared_sparse_seed0       | char_ngram_shared_sparse_seed0 |         -0.0175 |  -0.0407 |    0.0052 |    0.1373 |         10000 | 1200 |         1      |
| sparse         | overall             | bpe_shared_sparse_seed0        | unigram_shared_sparse_seed0    |         -0.0029 |  -0.0094 |    0.0035 |    0.3835 |         10000 | 9600 |         0.7669 |
| sparse         | romance             | bpe_shared_sparse_seed0        | unigram_shared_sparse_seed0    |          0.0024 |  -0.0219 |    0.0263 |    0.8462 |         10000 | 1800 |         1      |
| sparse         | east_slavic         | bpe_shared_sparse_seed0        | unigram_shared_sparse_seed0    |          0      |  -0.021  |    0.0207 |    0.9955 |         10000 |  900 |         1      |
| sparse         | indo_aryan          | bpe_shared_sparse_seed0        | unigram_shared_sparse_seed0    |         -0.0067 |  -0.0167 |    0.0033 |    0.2303 |         10000 |  600 |         1      |
| sparse         | turkic_oghuz        | bpe_shared_sparse_seed0        | unigram_shared_sparse_seed0    |         -0.015  |  -0.0383 |    0.01   |    0.2279 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | bpe_shared_sparse_seed0        | unigram_shared_sparse_seed0    |          0      |  -0.0117 |    0.0117 |    1      |         10000 |  600 |         1      |
| sparse         | sinitic             | bpe_shared_sparse_seed0        | unigram_shared_sparse_seed0    |          0.008  |  -0.0111 |    0.0269 |    0.3917 |         10000 |  900 |         1      |
| sparse         | scandinavian_uralic | bpe_shared_sparse_seed0        | unigram_shared_sparse_seed0    |          0.0049 |  -0.0137 |    0.0239 |    0.6191 |         10000 | 1200 |         1      |
| sparse         | overall             | bpe_shared_sparse_seed0        | char_ngram_shared_sparse_seed0 |          0.0176 |   0.0105 |    0.0248 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | bpe_shared_sparse_seed0        | char_ngram_shared_sparse_seed0 |         -0.0394 |  -0.0631 |   -0.0163 |    0.0007 |         10000 | 1800 |         0.0049 |
| sparse         | east_slavic         | bpe_shared_sparse_seed0        | char_ngram_shared_sparse_seed0 |          0.0762 |   0.0491 |    0.1043 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | indo_aryan          | bpe_shared_sparse_seed0        | char_ngram_shared_sparse_seed0 |          0.0483 |   0.0283 |    0.07   |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_oghuz        | bpe_shared_sparse_seed0        | char_ngram_shared_sparse_seed0 |          0.0417 |   0.0117 |    0.0717 |    0.0077 |         10000 |  600 |         0.1155 |
| sparse         | turkic_kipchak      | bpe_shared_sparse_seed0        | char_ngram_shared_sparse_seed0 |          0.035  |   0.0167 |    0.0534 |    0.0002 |         10000 |  600 |         0.0038 |
| sparse         | sinitic             | bpe_shared_sparse_seed0        | char_ngram_shared_sparse_seed0 |          0.0246 |   0.0046 |    0.0447 |    0.0162 |         10000 |  900 |         0.1944 |
| sparse         | scandinavian_uralic | bpe_shared_sparse_seed0        | char_ngram_shared_sparse_seed0 |          0.0117 |  -0.009  |    0.0318 |    0.2619 |         10000 | 1200 |         1      |
| sparse         | overall             | unigram_shared_sparse_seed0    | char_ngram_shared_sparse_seed0 |          0.0205 |   0.0131 |    0.0278 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | unigram_shared_sparse_seed0    | char_ngram_shared_sparse_seed0 |         -0.0418 |  -0.0649 |   -0.0187 |    0.0006 |         10000 | 1800 |         0.0048 |
| sparse         | east_slavic         | unigram_shared_sparse_seed0    | char_ngram_shared_sparse_seed0 |          0.0761 |   0.0496 |    0.1028 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | indo_aryan          | unigram_shared_sparse_seed0    | char_ngram_shared_sparse_seed0 |          0.055  |   0.035  |    0.0767 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_oghuz        | unigram_shared_sparse_seed0    | char_ngram_shared_sparse_seed0 |          0.0567 |   0.0267 |    0.0867 |    0.0002 |         10000 |  600 |         0.0034 |
| sparse         | turkic_kipchak      | unigram_shared_sparse_seed0    | char_ngram_shared_sparse_seed0 |          0.035  |   0.0167 |    0.0533 |    0.0004 |         10000 |  600 |         0.0072 |
| sparse         | sinitic             | unigram_shared_sparse_seed0    | char_ngram_shared_sparse_seed0 |          0.0166 |  -0.0031 |    0.0367 |    0.1041 |         10000 |  900 |         0.8327 |
| sparse         | scandinavian_uralic | unigram_shared_sparse_seed0    | char_ngram_shared_sparse_seed0 |          0.0067 |  -0.0139 |    0.0275 |    0.5172 |         10000 | 1200 |         1      |
| sparse         | overall             | byte_tuned_sparse_seed0        | bpe_tuned_sparse_seed0         |         -0.0502 |  -0.0579 |   -0.0424 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | byte_tuned_sparse_seed0        | bpe_tuned_sparse_seed0         |         -0.093  |  -0.1183 |   -0.0674 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | byte_tuned_sparse_seed0        | bpe_tuned_sparse_seed0         |         -0.0476 |  -0.0714 |   -0.0252 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | indo_aryan          | byte_tuned_sparse_seed0        | bpe_tuned_sparse_seed0         |         -0.0233 |  -0.0433 |   -0.005  |    0.0221 |         10000 |  600 |         0.221  |
| sparse         | turkic_oghuz        | byte_tuned_sparse_seed0        | bpe_tuned_sparse_seed0         |          0.0267 |   0.0033 |    0.05   |    0.0269 |         10000 |  600 |         0.3766 |
| sparse         | turkic_kipchak      | byte_tuned_sparse_seed0        | bpe_tuned_sparse_seed0         |         -0.0183 |  -0.0333 |   -0.005  |    0.0207 |         10000 |  600 |         0.2898 |
| sparse         | sinitic             | byte_tuned_sparse_seed0        | bpe_tuned_sparse_seed0         |         -0.1084 |  -0.1407 |   -0.0763 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | scandinavian_uralic | byte_tuned_sparse_seed0        | bpe_tuned_sparse_seed0         |         -0.0046 |  -0.0274 |    0.0171 |    0.6846 |         10000 | 1200 |         1      |
| sparse         | overall             | byte_tuned_sparse_seed0        | unigram_tuned_sparse_seed0     |         -0.0599 |  -0.0678 |   -0.0523 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | byte_tuned_sparse_seed0        | unigram_tuned_sparse_seed0     |         -0.0894 |  -0.1143 |   -0.0651 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | byte_tuned_sparse_seed0        | unigram_tuned_sparse_seed0     |         -0.0467 |  -0.0697 |   -0.0234 |    0.0003 |         10000 |  900 |         0.0033 |
| sparse         | indo_aryan          | byte_tuned_sparse_seed0        | unigram_tuned_sparse_seed0     |         -0.03   |  -0.0484 |   -0.0133 |    0.0024 |         10000 |  600 |         0.0264 |
| sparse         | turkic_oghuz        | byte_tuned_sparse_seed0        | unigram_tuned_sparse_seed0     |          0.0217 |   0      |    0.0434 |    0.0516 |         10000 |  600 |         0.5675 |
| sparse         | turkic_kipchak      | byte_tuned_sparse_seed0        | unigram_tuned_sparse_seed0     |         -0.0117 |  -0.0283 |    0.005  |    0.2059 |         10000 |  600 |         1      |
| sparse         | sinitic             | byte_tuned_sparse_seed0        | unigram_tuned_sparse_seed0     |         -0.1221 |  -0.1524 |   -0.0915 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | scandinavian_uralic | byte_tuned_sparse_seed0        | unigram_tuned_sparse_seed0     |         -0.0129 |  -0.0353 |    0.0097 |    0.2619 |         10000 | 1200 |         1      |
| sparse         | overall             | byte_tuned_sparse_seed0        | char_ngram_tuned_sparse_seed0  |         -0.0614 |  -0.0697 |   -0.0532 |    0.0001 |         10000 | 9600 |         0.002  |
| sparse         | romance             | byte_tuned_sparse_seed0        | char_ngram_tuned_sparse_seed0  |         -0.183  |  -0.2088 |   -0.1567 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | byte_tuned_sparse_seed0        | char_ngram_tuned_sparse_seed0  |          0.0159 |  -0.013  |    0.0448 |    0.2852 |         10000 |  900 |         1      |
| sparse         | indo_aryan          | byte_tuned_sparse_seed0        | char_ngram_tuned_sparse_seed0  |          0.025  |  -0.0017 |    0.0517 |    0.0622 |         10000 |  600 |         0.5597 |
| sparse         | turkic_oghuz        | byte_tuned_sparse_seed0        | char_ngram_tuned_sparse_seed0  |          0.0267 |   0.0017 |    0.0517 |    0.0344 |         10000 |  600 |         0.4472 |
| sparse         | turkic_kipchak      | byte_tuned_sparse_seed0        | char_ngram_tuned_sparse_seed0  |         -0.005  |  -0.0217 |    0.0117 |    0.6211 |         10000 |  600 |         1      |
| sparse         | sinitic             | byte_tuned_sparse_seed0        | char_ngram_tuned_sparse_seed0  |         -0.1325 |  -0.1631 |   -0.1019 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | scandinavian_uralic | byte_tuned_sparse_seed0        | char_ngram_tuned_sparse_seed0  |         -0.0471 |  -0.0692 |   -0.0248 |    0.0002 |         10000 | 1200 |         0.0036 |
| sparse         | overall             | bpe_tuned_sparse_seed0         | unigram_tuned_sparse_seed0     |         -0.0097 |  -0.0166 |   -0.0028 |    0.0062 |         10000 | 9600 |         0.031  |
| sparse         | romance             | bpe_tuned_sparse_seed0         | unigram_tuned_sparse_seed0     |          0.0036 |  -0.0208 |    0.0269 |    0.7647 |         10000 | 1800 |         1      |
| sparse         | east_slavic         | bpe_tuned_sparse_seed0         | unigram_tuned_sparse_seed0     |          0.001  |  -0.0188 |    0.021  |    0.9327 |         10000 |  900 |         1      |
| sparse         | indo_aryan          | bpe_tuned_sparse_seed0         | unigram_tuned_sparse_seed0     |         -0.0067 |  -0.02   |    0.0067 |    0.3256 |         10000 |  600 |         1      |
| sparse         | turkic_oghuz        | bpe_tuned_sparse_seed0         | unigram_tuned_sparse_seed0     |         -0.005  |  -0.03   |    0.02   |    0.7154 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | bpe_tuned_sparse_seed0         | unigram_tuned_sparse_seed0     |          0.0067 |  -0.0067 |    0.02   |    0.3128 |         10000 |  600 |         1      |
| sparse         | sinitic             | bpe_tuned_sparse_seed0         | unigram_tuned_sparse_seed0     |         -0.0137 |  -0.0369 |    0.0082 |    0.2357 |         10000 |  900 |         1      |
| sparse         | scandinavian_uralic | bpe_tuned_sparse_seed0         | unigram_tuned_sparse_seed0     |         -0.0083 |  -0.0316 |    0.0143 |    0.4748 |         10000 | 1200 |         1      |
| sparse         | overall             | bpe_tuned_sparse_seed0         | char_ngram_tuned_sparse_seed0  |         -0.0113 |  -0.0187 |   -0.0039 |    0.0033 |         10000 | 9600 |         0.0198 |
| sparse         | romance             | bpe_tuned_sparse_seed0         | char_ngram_tuned_sparse_seed0  |         -0.09   |  -0.114  |   -0.0665 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | bpe_tuned_sparse_seed0         | char_ngram_tuned_sparse_seed0  |          0.0635 |   0.0367 |    0.0911 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | indo_aryan          | bpe_tuned_sparse_seed0         | char_ngram_tuned_sparse_seed0  |          0.0483 |   0.025  |    0.0733 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_oghuz        | bpe_tuned_sparse_seed0         | char_ngram_tuned_sparse_seed0  |          0      |  -0.0267 |    0.0267 |    0.9956 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | bpe_tuned_sparse_seed0         | char_ngram_tuned_sparse_seed0  |          0.0133 |  -0.0017 |    0.0283 |    0.0761 |         10000 |  600 |         0.7732 |
| sparse         | sinitic             | bpe_tuned_sparse_seed0         | char_ngram_tuned_sparse_seed0  |         -0.0241 |  -0.0481 |    0.0001 |    0.0501 |         10000 |  900 |         0.5009 |
| sparse         | scandinavian_uralic | bpe_tuned_sparse_seed0         | char_ngram_tuned_sparse_seed0  |         -0.0425 |  -0.0643 |   -0.02   |    0.0006 |         10000 | 1200 |         0.0102 |
| sparse         | overall             | unigram_tuned_sparse_seed0     | char_ngram_tuned_sparse_seed0  |         -0.0015 |  -0.0087 |    0.0059 |    0.6836 |         10000 | 9600 |         0.7669 |
| sparse         | romance             | unigram_tuned_sparse_seed0     | char_ngram_tuned_sparse_seed0  |         -0.0936 |  -0.117  |   -0.0708 |    0.0001 |         10000 | 1800 |         0.002  |
| sparse         | east_slavic         | unigram_tuned_sparse_seed0     | char_ngram_tuned_sparse_seed0  |          0.0625 |   0.0354 |    0.0891 |    0.0001 |         10000 |  900 |         0.002  |
| sparse         | indo_aryan          | unigram_tuned_sparse_seed0     | char_ngram_tuned_sparse_seed0  |          0.055  |   0.0317 |    0.0783 |    0.0001 |         10000 |  600 |         0.002  |
| sparse         | turkic_oghuz        | unigram_tuned_sparse_seed0     | char_ngram_tuned_sparse_seed0  |          0.005  |  -0.02   |    0.0317 |    0.7153 |         10000 |  600 |         1      |
| sparse         | turkic_kipchak      | unigram_tuned_sparse_seed0     | char_ngram_tuned_sparse_seed0  |          0.0067 |  -0.0083 |    0.0233 |    0.3945 |         10000 |  600 |         1      |
| sparse         | sinitic             | unigram_tuned_sparse_seed0     | char_ngram_tuned_sparse_seed0  |         -0.0104 |  -0.0339 |    0.0131 |    0.3829 |         10000 |  900 |         1      |
| sparse         | scandinavian_uralic | unigram_tuned_sparse_seed0     | char_ngram_tuned_sparse_seed0  |         -0.0342 |  -0.0552 |   -0.0134 |    0.0011 |         10000 | 1200 |         0.0176 |

## Operational descriptors (cost vs. performance)

| tokenizer   | arm    | architecture   |   seconds_per_epoch |   macro_f1 |   vocab_size |   fertility |   mean_length |   median_length |   p99_length |   max_length |   embedding_params |   encoder_params |   total_params |   performance_per_parameter |   inference_ms_per_sentence |
|:------------|:-------|:---------------|--------------------:|-----------:|-------------:|------------:|--------------:|----------------:|-------------:|-------------:|-------------------:|-----------------:|---------------:|----------------------------:|----------------------------:|
| bpe         | shared | dense          |              7.5725 |     0.9121 |         4000 |      0.7074 |       23.545  |              19 |          111 |          643 |             512000 |           512000 |        1028000 |                      0.1598 |                      0.0264 |
| bpe         | shared | sparse         |              8.3752 |     0.8962 |         4000 |      0.7074 |       23.545  |              19 |          111 |          643 |             512000 |           528512 |        1044512 |                      0.157  |                      0.0302 |
| bpe         | tuned  | dense          |              8.5273 |     0.9124 |         4000 |      0.7074 |       23.545  |              19 |          111 |          643 |             512000 |           512000 |        1028000 |                      0.1598 |                      0.0264 |
| bpe         | tuned  | sparse         |              4.5301 |     0.89   |         4000 |      0.7074 |       23.545  |              19 |          111 |          643 |             512000 |           528512 |        1044512 |                      0.1559 |                      0.0302 |
| byte        | shared | dense          |              4.7771 |     0.8681 |          257 |      1.5366 |       51.1469 |              39 |          285 |         1298 |              32896 |            32896 |          66049 |                      0.1922 |                      0.0228 |
| byte        | shared | sparse         |              5.5378 |     0.8399 |          257 |      1.5366 |       51.1469 |              39 |          285 |         1298 |              32896 |            49408 |          82561 |                      0.1859 |                      0.0303 |
| byte        | tuned  | dense          |              3.8934 |     0.8686 |          257 |      1.5366 |       51.1469 |              39 |          285 |         1298 |              32896 |            32896 |          66049 |                      0.1923 |                      0.0228 |
| byte        | tuned  | sparse         |              4.0527 |     0.8392 |          257 |      1.5366 |       51.1469 |              39 |          285 |         1298 |              32896 |            49408 |          82561 |                      0.1858 |                      0.0303 |
| char_ngram  | shared | dense          |              7.6154 |     0.8885 |         4002 |      0.9493 |       31.5977 |              26 |          144 |         1193 |             512256 |           512256 |        1028514 |                      0.1556 |                      0.0396 |
| char_ngram  | shared | sparse         |              5.11   |     0.88   |         4002 |      0.9493 |       31.5977 |              26 |          144 |         1193 |             512256 |           528768 |        1045026 |                      0.1541 |                      0.0326 |
| char_ngram  | tuned  | dense          |              1.7742 |     0.8899 |         4002 |      0.9493 |       31.5977 |              26 |          144 |         1193 |             512256 |           512256 |        1028514 |                      0.1559 |                      0.0396 |
| char_ngram  | tuned  | sparse         |              4.9269 |     0.8945 |         4002 |      0.9493 |       31.5977 |              26 |          144 |         1193 |             512256 |           528768 |        1045026 |                      0.1567 |                      0.0326 |
| unigram     | shared | dense          |              7.6307 |     0.909  |         4000 |      0.7273 |       24.2092 |              19 |          113 |          632 |             512000 |           512000 |        1028000 |                      0.1592 |                      0.0252 |
| unigram     | shared | sparse         |              5.0424 |     0.8986 |         4000 |      0.7273 |       24.2092 |              19 |          113 |          632 |             512000 |           528512 |        1044512 |                      0.1574 |                      0.0243 |
| unigram     | tuned  | dense          |              8.7622 |     0.9093 |         4000 |      0.7273 |       24.2092 |              19 |          113 |          632 |             512000 |           512000 |        1028000 |                      0.1593 |                      0.0252 |
| unigram     | tuned  | sparse         |              4.6334 |     0.8933 |         4000 |      0.7273 |       24.2092 |              19 |          113 |          632 |             512000 |           528512 |        1044512 |                      0.1565 |                      0.0243 |

## Shared-vs-tuned gap

| tokenizer   | architecture   |   macro_f1_shared |   std_shared |   macro_f1_tuned |   std_tuned |   delta_f1 |
|:------------|:---------------|------------------:|-------------:|-----------------:|------------:|-----------:|
| bpe         | dense          |            0.9121 |       0.0043 |           0.9124 |      0.0048 |     0.0003 |
| bpe         | sparse         |            0.8962 |       0.0012 |           0.89   |      0.0053 |    -0.0061 |
| byte        | dense          |            0.8681 |       0.0006 |           0.8686 |      0.0006 |     0.0006 |
| byte        | sparse         |            0.8399 |       0.002  |           0.8392 |      0.005  |    -0.0007 |
| char_ngram  | dense          |            0.8885 |       0.0041 |           0.8899 |      0.0038 |     0.0014 |
| char_ngram  | sparse         |            0.88   |       0.0024 |           0.8945 |      0.0007 |     0.0145 |
| unigram     | dense          |            0.909  |       0.0022 |           0.9093 |      0.0029 |     0.0003 |
| unigram     | sparse         |            0.8986 |       0.0017 |           0.8933 |      0.0005 |    -0.0053 |

## `srp`/`tat` digraphia error breakdown

| tokenizer   | architecture   | lang   | script_tag   |   n |   accuracy | most_confused_with   |
|:------------|:---------------|:-------|:-------------|----:|-----------:|:---------------------|
| bpe         | dense          | srp    | cyrillic     | 167 |     0.8942 | rus                  |
| bpe         | dense          | srp    | latin        | 133 |     0.8835 | ita                  |
| bpe         | dense          | tat    | cyrillic     | 208 |     0.9559 | bel                  |
| bpe         | dense          | tat    | latin        |  92 |     0.8243 | tur                  |
| bpe         | sparse         | srp    | cyrillic     | 167 |     0.8872 | rus                  |
| bpe         | sparse         | srp    | latin        | 133 |     0.8647 | est                  |
| bpe         | sparse         | tat    | cyrillic     | 208 |     0.9447 | kaz                  |
| bpe         | sparse         | tat    | latin        |  92 |     0.8496 | aze                  |
| byte        | dense          | srp    | cyrillic     | 167 |     0.9351 | ukr                  |
| byte        | dense          | srp    | latin        | 133 |     0.8784 | est                  |
| byte        | dense          | tat    | cyrillic     | 208 |     0.9455 | bel                  |
| byte        | dense          | tat    | latin        |  92 |     0.8351 | tur                  |
| byte        | sparse         | srp    | cyrillic     | 167 |     0.8703 | rus                  |
| byte        | sparse         | srp    | latin        | 133 |     0.8296 | est                  |
| byte        | sparse         | tat    | cyrillic     | 208 |     0.9287 | bel                  |
| byte        | sparse         | tat    | latin        |  92 |     0.7862 | tur                  |
| char_ngram  | dense          | srp    | cyrillic     | 167 |     0.7415 | rus                  |
| char_ngram  | dense          | srp    | latin        | 133 |     0.8033 | ita                  |
| char_ngram  | dense          | tat    | cyrillic     | 208 |     0.887  | kaz                  |
| char_ngram  | dense          | tat    | latin        |  92 |     0.7156 | aze                  |
| char_ngram  | sparse         | srp    | cyrillic     | 167 |     0.7515 | rus                  |
| char_ngram  | sparse         | srp    | latin        | 133 |     0.8546 | fin                  |
| char_ngram  | sparse         | tat    | cyrillic     | 208 |     0.8782 | kaz                  |
| char_ngram  | sparse         | tat    | latin        |  92 |     0.7355 | aze                  |
| unigram     | dense          | srp    | cyrillic     | 167 |     0.8922 | rus                  |
| unigram     | dense          | srp    | latin        | 133 |     0.8697 | por                  |
| unigram     | dense          | tat    | cyrillic     | 208 |     0.9631 | bel                  |
| unigram     | dense          | tat    | latin        |  92 |     0.8243 | tur                  |
| unigram     | sparse         | srp    | cyrillic     | 167 |     0.8912 | rus                  |
| unigram     | sparse         | srp    | latin        | 133 |     0.8546 | ind                  |
| unigram     | sparse         | tat    | cyrillic     | 208 |     0.9495 | kaz                  |
| unigram     | sparse         | tat    | latin        |  92 |     0.8116 | aze                  |
