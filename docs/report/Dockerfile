# TeX Live with the packages and fonts the reports need. Used by the compose service `docs`:
#   docker compose --profile docs run --rm docs
# which writes the PDFs to docs/pdf.
FROM texlive/texlive:latest-small
RUN tlmgr update --self && tlmgr install tcolorbox environ titlesec multirow cleveref pgf pgfplots siunitx fvextra \
      csquotes enumitem booktabs tabularray ninecolors xcolor float caption fancyhdr \
      lastpage xurl upquote fontawesome5 tocloft parskip sourcesans sourceserif archivo sourcecodepro \
      fontaxes mweights inter titling makecell colortbl listings pdfpages emptypage \
    && rm -rf /usr/local/texlive/*/tlpkg/backups/*
RUN tlmgr install tikzfill pdfcol listingsutf8 bitset bigintcalc l3packages && rm -rf /usr/local/texlive/*/tlpkg/backups/*
WORKDIR /work
