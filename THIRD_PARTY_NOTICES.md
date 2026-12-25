# Third-party material

whichmodel's own code is under the MIT License, see [LICENSE](LICENSE). The package also contains
`known.json.gz`, which is made from the work of Tomáš Bruckner.

## The answers and the bills

What public models answered, and how many tokens were billed for the questions, comes from

> Tomáš Bruckner, "Single-token output distributions as behavioral fingerprints of large language
> models", dataset, 2026, https://doi.org/10.5281/zenodo.21278557

licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/.

Changes: the answers are counted for each model and question, without those that were empty or cut off
by the token limit; the billed tokens are grouped by tokenizer.
[`benchmarks/build_known.py`](benchmarks/build_known.py) makes the file.

## The questions

The 60 questions and their system prompts come from the software of the same study,
https://doi.org/10.5281/zenodo.21278793, licensed under the MIT License:

> Copyright (c) 2026 Tomáš Bruckner
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
> associated documentation files (the "Software"), to deal in the Software without restriction,
> including without limitation the rights to use, copy, modify, merge, publish, distribute,
> sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
> NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
> DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
> OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
