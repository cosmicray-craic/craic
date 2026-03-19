---
title: 'CRAIC: Cosmic Ray Acceleration and Interaction with Clouds '
tags:
  - Python
  - astronomy
  - cosmic rays
  - supernova remnants
  - particle acceleration
  - molecular clouds
authors:
  - name: Alison Mitchell
    orcid: 0000-0000-0000-0000
    equal-contrib: true
    affiliation: "1, 2" # (Multiple affiliations must be quoted)
  - name: Hayden Ping Hei Ng
    orcid: 0000-0000-0000-0000
    equal-contrib: true
    affiliation: "2, 3" # (Multiple affiliations must be quoted)
  - name: Author with no affiliation
    corresponding: true # (This is how to denote the corresponding author)
    affiliation: 3
affiliations:
 - name: 
   index: 1
   ror: 00hx57361
 - name: 
   index: 2
 - name: 
   index: 3
date: 13 August 2017
bibliography: paper.bib

# Optional fields if submitting to a AAS journal too, see this blog post:
# https://blog.joss.theoj.org/2018/12/a-new-collaboration-with-aas-publishing
aas-doi: 10.3847/xxxxx <- update this with the DOI from AAS once you know it.
aas-journal: Astrophysical Journal <- The name of the AAS journal.
---

# Statement of need

Cosmic rays are relativistic particles, mainly protons, and are ubiquitous in the Universe. Some energetic cosmic rays can reach $E > 1 \rm{PeV}$, and the accelerators that accelerate them to such energies are known as PeVatrons. The origin of these PeVatrons is one of the most important problems in astrophsyics in the recent decade. Although some PeVatrons are not detectable, we can infer their physical properties by the intereactions between the cosmic rays they accelerate and nearby dense, cold molecular gases called molecular clouds. However, the lack of self-consistent theoretical framework of the SNR-MC cosmic-ray interactions makes observers hard to infer the properties of PeVatrons from the analysed gamma-ray, and possibly neutrino signatures. 


- Why SNR-MC?

Molecular clouds are dense, cold molecular gases abundant in the interstallar medium. They are the stellar nurseries, forming protostars and stars upon gravitational collapse. When cosmic rays interact with molecular clouds, gamma-rays and neutrinos are produced as a result of pion decay from proton-proton interactions.

Supernova remnants are the most popular class of cosmic-ray accelerators, as shocks from supernova explosions can accelerate particles effectively. After being accelerated and escaping the supernova remnants, the cosmic rays will propagate in the interstellar medium, until interacting with matter or radiation. If there is a molecular cloud near the supernova remnants, the accelerated cosmic rays will be illuminated on one side of the molecular cloud. The penetration depth of cosmic rays at different energies depends on the energy spectrum of the accelerated cosmic rays, which in turns depends on the properties of the supernova remnant. 

The CRAIC package mainly focuses on the interactions between supernova remnants and molecular clouds, as this kind of systems are abundantly observed in gamma-ray catalogues but their physical properties are rarely constrained by a covariant theoretical framework.


- why open-source?
This model is  would greatly improve our understanding on the physcial properties of the SNR accelerating PeV cosmic rays, and hence a vital part of our model becomes open-source for easier use 

# Summary

‘CRAIC’ is a Python package that models the acceleration of cosmic rays by supernova remnant shocks, and how they interact with clouds of dense molecular gas. 

# Citations

Citations to entries in paper.bib should be in
[rMarkdown](http://rmarkdown.rstudio.com/authoring_bibliographies_and_citations.html)
format.

If you want to cite a software repository URL (e.g. something on GitHub without a preferred
citation) then you can do it with the example BibTeX entry below for @fidgit.

For a quick reference, the following citation commands can be used:
- `@author:2001`  ->  "Author et al. (2001)"
- `[@author:2001]` -> "(Author et al., 2001)"
- `[@author1:2001; @author2:2001]` -> "(Author1 et al., 2001; Author2 et al., 2002)"

# Figures

Figures can be included like this:
![Caption for example figure.\label{fig:example}](figure.png)
and referenced from text using \autoref{fig:example}.

Figure sizes can be customized by adding an optional second parameter:
![Caption for example figure.](figure.png){ width=20% }

# Acknowledgements

We acknowledge contributions from Brigitta Sipocz, Syrtis Major, and Semyeong
Oh, and support from Kathryn Johnston during the genesis of this project.

# References

