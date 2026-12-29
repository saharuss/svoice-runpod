/** Who made the model. The licence asks for this wherever the work is shown. */
export function ModelCredit() {
  return (
    <p className="[&_a]:underline [&_a:hover]:text-purple-400">
      The separation model is SVoice (SWave) by Eliya Nachmani, Yossi Adi and Lior Wolf, published by
      Meta as <a href="https://github.com/facebookresearch/svoice">facebookresearch/svoice</a> under{" "}
      <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>. This site is a
      derivative under the same licence.
    </p>
  );
}
