#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;

struct Spec { const char* id; const char* name; float lo, hi, def; const char* unit; };
static const Spec specs[] = {
    {"pre","Pre-delay",0,200,25," ms"}, {"decay","Decay",0.2f,12,3," s"}, {"size","Size",20,100,70," %"},
    {"diff","Diffusion",0,100,70," %"}, {"rate","Mod rate",0.1f,5,0.8f," Hz"}, {"mod","Mod depth",0,100,32," %"}, {"low","Low cut",20,1000,160," Hz"},
    {"high","High cut",1000,18000,8000," Hz"}, {"duck","Ducking",0,100,0," %"}, {"mix","Mix",0,100,30," %"} };

class TillabaevReverb : public AudioProcessor
{
public:
    AudioProcessorValueTreeState state;
    TillabaevReverb() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo())
                                                  .withOutput("Out", AudioChannelSet::stereo())),
                  state(*this, nullptr, "P", layout()) {}

    static AudioProcessorValueTreeState::ParameterLayout layout()
    {
        AudioProcessorValueTreeState::ParameterLayout l;
        for (auto& s : specs)
            l.add(std::make_unique<AudioParameterFloat>(ParameterID{s.id,1}, s.name, s.lo, s.hi, s.def));
        l.add(std::make_unique<AudioParameterChoice>(ParameterID{"mode",1}, "Mode",
              StringArray{"Room","Plate 1","Plate 2","Hall","Shimmer"}, 3));
        return l;
    }

    void prepareToPlay(double sr, int block) override
    {
        rate = sr;
        dsp::ProcessSpec mono { sr, (uint32) block, 1 }, stereo { sr, (uint32) block, 2 };
        for (auto& d : lines) { d.setMaximumDelayInSamples((int) (sr * 0.2)); d.prepare(mono); }
        for (auto& d : allpass) { d.setMaximumDelayInSamples((int) (sr * 0.05)); d.prepare(mono); }
        pre.setMaximumDelayInSamples((int) (sr * 0.25)); pre.prepare(stereo);
        hp.prepare(stereo); lp.prepare(stereo);
        hp.setType(dsp::StateVariableTPTFilterType::highpass);
        lp.setType(dsp::StateVariableTPTFilterType::lowpass);
        envelope = phase = grain = 0.0f;
        octave.assign((size_t) (sr * 0.1), 0.0f);
        write = 0;
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& b) const override
    {
        return b.getMainInputChannelSet() == AudioChannelSet::stereo()
            && b.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }
    float value(const char* id) const { return state.getRawParameterValue(id)->load(); }

    void processBlock(AudioBuffer<float>& buf, MidiBuffer&) override
    {
        ScopedNoDenormals noDenormals;
        const int mode = (int) value("mode");
        const float scale = std::array<float, 5>{0.45f, 0.65f, 0.85f, 1.25f, 1.3f}[(size_t) mode] * (0.3f + 0.7f * value("size") / 100.0f);
        const float decay = value("decay"), diff = 0.75f * value("diff") / 100.0f;
        const float depth = value("mod") * 0.00006f * (float) rate / 10.0f;
        const float duck = value("duck") / 100.0f, mix = value("mix") / 100.0f;
        pre.setDelay(value("pre") * 0.001f * (float) rate);
        hp.setCutoffFrequency(value("low"));
        lp.setCutoffFrequency(jmin(value("high"), (float) rate * 0.45f));

        const float ms[8] = { 29.7f, 37.1f, 41.1f, 43.7f, 53.0f, 59.9f, 67.7f, 73.1f };
        const float apMs[4] = { 4.7f, 3.6f, 12.7f, 9.3f };
        float length[8], gain[8];
        for (int k = 0; k < 8; ++k)
        {
            length[k] = ms[k] * scale * 0.001f * (float) rate;
            gain[k] = std::pow(10.0f, -3.0f * length[k] / (decay * (float) rate));
        }

        for (int i = 0; i < buf.getNumSamples(); ++i)
        {
            float dry[2], in[2];
            for (int ch = 0; ch < 2; ++ch)
            {
                dry[ch] = buf.getSample(ch, i);
                pre.pushSample(ch, dry[ch]);
                in[ch] = pre.popSample(ch);
            }
            if (mode == 4) // shimmer: bir oktava yuqori qaytariq
            {
                const int n = (int) octave.size();
                const float window = (float) n * 0.8f;
                grain += 1.0f / window;
                if (grain >= 1.0f) grain -= 1.0f;
                float up = 0.0f;
                for (float offset : { 0.0f, 0.5f })
                {
                    const float t = std::fmod(grain + offset, 1.0f);
                    const int at = (write - 1 - (int) ((1.0f - t) * window) + 2 * n) % n;
                    up += octave[(size_t) at] * std::sin(MathConstants<float>::pi * t);
                }
                const float feed = 0.15f * std::tanh(up);
                in[0] += feed;
                in[1] += feed;
            }
            for (int k = 0; k < 4; ++k) // diffuziya
            {
                float& x = in[k / 2];
                const float d = allpass[k].popSample(0, apMs[k] * 0.001f * (float) rate);
                const float v = x + diff * d;
                allpass[k].pushSample(0, v);
                x = d - diff * v;
            }

            phase += MathConstants<float>::twoPi * value("rate") / (float) rate;
            if (phase > MathConstants<float>::twoPi) phase -= MathConstants<float>::twoPi;

            float out[8], sum = 0.0f;
            for (int k = 0; k < 8; ++k)
            {
                out[k] = lines[k].popSample(0, length[k] + depth * (1.0f + std::sin(phase + k * 0.8f)));
                sum += out[k];
            }
            for (int k = 0; k < 8; ++k)
                lines[k].pushSample(0, in[k % 2] * 0.5f + gain[k] * (out[k] - 0.25f * sum));

            octave[(size_t) write] = 0.25f * (out[0] + out[1] + out[2] + out[3]);
            write = (write + 1) % (int) octave.size();

            const float peak = jmax(std::abs(dry[0]), std::abs(dry[1]));
            envelope = peak > envelope ? peak : envelope * (1.0f - 8.0f / (float) rate);
            const float ducking = 1.0f - duck * jmin(1.0f, envelope * 3.0f);

            for (int ch = 0; ch < 2; ++ch)
            {
                float wet = (out[ch] + out[ch + 2] + out[ch + 4] + out[ch + 6]) * 0.5f;
                wet = lp.processSample(ch, hp.processSample(ch, wet));
                buf.setSample(ch, i, dry[ch] * (1.0f - mix) + wet * ducking * mix);
            }
        }
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "Tillabaev Reverb"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 12.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}
    void getStateInformation(MemoryBlock& d) override
    {
        if (auto xml = state.copyState().createXml()) copyXmlToBinary(*xml, d);
    }
    void setStateInformation(const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary(data, size)) state.replaceState(ValueTree::fromXml(*xml));
    }

private:
    dsp::DelayLine<float, dsp::DelayLineInterpolationTypes::Linear> lines[8], allpass[4], pre;
    dsp::StateVariableTPTFilter<float> hp, lp;
    double rate = 44100.0;
    float envelope = 0.0f, phase = 0.0f, grain = 0.0f;
    std::vector<float> octave;
    int write = 0;
};

// Interfeys: qora fon, oq yozuv, to'q sariq urg'u
class Editor : public AudioProcessorEditor, private Timer
{
public:
    Editor(TillabaevReverb& p) : AudioProcessorEditor(p), proc(p)
    {
        const Colour ink(0xfff2f2f2), accent(0xffe8772e);
        for (int k = 0; k < 10; ++k)
        {
            auto& s = knobs[k];
            s.setSliderStyle(Slider::RotaryHorizontalVerticalDrag);
            s.setTextBoxStyle(Slider::TextBoxBelow, false, 80, 18);
            s.setColour(Slider::rotarySliderFillColourId, accent);
            s.setColour(Slider::rotarySliderOutlineColourId, Colour(0xff2b2b2b));
            s.setColour(Slider::thumbColourId, ink);
            s.setColour(Slider::textBoxTextColourId, ink);
            s.setColour(Slider::textBoxOutlineColourId, Colours::transparentBlack);
            addAndMakeVisible(s);
            attach[k] = std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(p.state, specs[k].id, s);
            s.setNumDecimalPlacesToDisplay((k == 1 || k == 4) ? 2 : 0);
            s.textFromValueFunction = [k](double v) { return String(v, (k == 1 || k == 4) ? 2 : 0) + specs[k].unit; };
            s.updateText();
        }
        mode.addItemList({"Room","Plate 1","Plate 2","Hall","Shimmer"}, 1);
        mode.setColour(ComboBox::backgroundColourId, Colour(0xff151515));
        mode.setColour(ComboBox::textColourId, ink);
        addAndMakeVisible(mode);
        modeAttach = std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(p.state, "mode", mode);
        setSize(640, 460);
        startTimerHz(20);
    }

    void paint(Graphics& g) override
    {
        const Colour ink(0xfff2f2f2), accent(0xffe8772e);
        g.fillAll(Colour(0xff000000));
        g.setColour(ink);
        g.setFont(FontOptions(24.0f, Font::bold));
        g.drawText("TILLABAEV REVERB", 20, 12, 250, 30, Justification::left);
        g.setFont(FontOptions(13.0f));
        for (int k = 0; k < 10; ++k)
            g.drawText(specs[k].name, knobs[k].getX(), knobs[k].getY() - 16, knobs[k].getWidth(), 16, Justification::centred);

        // So'nish grafigi: pre-delay va decay ko'rinadi
        const float start = 20.0f + proc.value("pre") * 0.3f, decay = proc.value("decay");
        for (float x = start; x < 620.0f; x += 7.0f)
        {
            const float h = 80.0f * std::pow(10.0f, -3.0f * (x - start) / (decay * 90.0f));
            g.setColour(accent.withAlpha(0.25f + 0.75f * h / 80.0f));
            g.fillRoundedRectangle(x, 440.0f - h, 4.0f, jmax(2.0f, h), 2.0f);
        }
    }

    void resized() override
    {
        mode.setBounds(500, 14, 120, 28);
        for (int k = 0; k < 9; ++k)
            knobs[k].setBounds(30 + (k % 3) * 140, 66 + (k / 3) * 100, 110, 82);
        knobs[9].setBounds(464, 110, 156, 184);
    }

private:
    void timerCallback() override { repaint(); }
    TillabaevReverb& proc;
    Slider knobs[10];
    ComboBox mode;
    std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> attach[10];
    std::unique_ptr<AudioProcessorValueTreeState::ComboBoxAttachment> modeAttach;
};

AudioProcessorEditor* TillabaevReverb::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new TillabaevReverb(); }
