#include "model_quantized_mlp.h"

#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include <math.h>
#include <string.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

struct DateTime {
    int year = 0;
    int month = 0;
    int day = 0;
    int hour = 0;
    int minute = 0;
};

// Input quantization
constexpr float scale_in = 0.07162250578403473f;
constexpr int8_t zero_point_in = -47;

// Output dequantization
constexpr float scale_out = 0.01867230236530304f;
constexpr int8_t zero_point_out = -79;

// Scaling for inverse_transform
constexpr float scaler_mean = 1.08628080f;
constexpr float scaler_scale = 1.09102497f;

constexpr int kNumFeatures = 230;
constexpr int kStepFeatures = 7;
constexpr int kWindowSize  = 30;   // last 30 steps

constexpr int kArenaSize = 4 * 1024;
uint8_t tensor_arena[kArenaSize];

uint32_t last_inference_time = 999999;

tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;

float window[kWindowSize][kStepFeatures];
int window_idx = 0;  // circular buffer index
int window_size = 0;

DateTime lastdt, curdt;

int8_t model_input[kNumFeatures];

float running_sum[kStepFeatures] = {0.0f};
float running_sum_sq[kStepFeatures] = {0.0f};

inline int8_t quantize_input(float x) {
    return int8_t(round(x / scale_in + zero_point_in));
}

inline float dequantize_output(int8_t y) {
    return scale_out * (y - zero_point_out);
}

inline float inverse_transform(float y) {
    return y * scaler_scale + scaler_mean;
}

// compute day of week (0 = Sunday, 6 = Saturday)
int day_of_week(int y, int m, int d) {
    if (m < 3) {
        m += 12;
        y -= 1;
    }
    int K = y % 100;
    int J = y / 100;
    int f = d + 13*(m + 1)/5 + K + K/4 + J/4 + 5*J;
    return (f % 7 + 6) % 7;
}

// parse string "YYYYMMDDHHMM" into DateTime
bool parse_datetime(const char* str, DateTime &dt) {
    if (strlen(str) < 12) return false;
    dt.year   = (str[0]-'0')*1000 + (str[1]-'0')*100 + (str[2]-'0')*10 + (str[3]-'0');
    dt.month  = (str[4]-'0')*10 + (str[5]-'0');
    dt.day    = (str[6]-'0')*10 + (str[7]-'0');
    dt.hour   = (str[8]-'0')*10 + (str[9]-'0');
    dt.minute = (str[10]-'0')*10 + (str[11]-'0');
    return true;
}

// Return true if dt2 is exactly 1 minute after dt1
bool is_next_minute(const DateTime& dt1, const DateTime& dt2) {
    int y = dt1.year, m = dt1.month, d = dt1.day, h = dt1.hour, min = dt1.minute;

    // Increment by one minute
    min++;
    if (min == 60) { min = 0; h++; }
    if (h == 24) { h = 0; d++; }

    // Days per month
    int dim[12] = {31,28,31,30,31,30,31,31,30,31,30,31};

    // Check for leap year and February
    bool is_leap = (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
    if (is_leap) dim[1] = 29;
    
    if (d > dim[m-1]) { d = 1; m++; }
    if (m > 12) { m = 1; y++; }

    return (y == dt2.year && m == dt2.month && d == dt2.day &&
            h == dt2.hour && min == dt2.minute);
}

// Compute per-feature mean/std
void compute_stats(float mean[kStepFeatures], float std[kStepFeatures]) {
    int n = window_size;
    if (n <= 0) { for (int j=0;j<kStepFeatures;++j){ mean[j]=0.0f; std[j]=0.0f;} return; }
    for (int j = 0; j < kStepFeatures; ++j) {
        mean[j] = running_sum[j] / n;
        float var = running_sum_sq[j] / n - mean[j] * mean[j];
        std[j] = sqrtf(fmaxf(var, 0.0f));
    }
}

// Engineer cyclical features + stats
int engineer_features(DateTime &dt, int8_t model_input[], int idx) {
    // cyclical time features
    float month = float(dt.month - 1);
    float hour  = float(dt.hour);
    int dow     = day_of_week(dt.year, dt.month, dt.day);

    model_input[idx++] = quantize_input(sinf(2.0f * M_PI * month / 12.0f));
    model_input[idx++] = quantize_input(cosf(2.0f * M_PI * month / 12.0f));
    model_input[idx++] = quantize_input(sinf(2.0f * M_PI * hour / 24.0f));
    model_input[idx++] = quantize_input(cosf(2.0f * M_PI * hour / 24.0f));
    model_input[idx++] = quantize_input(sinf(2.0f * M_PI * float(dow) / 7.0f));
    model_input[idx++] = quantize_input(cosf(2.0f * M_PI * float(dow) / 7.0f));

    // mean/std per feature
    float mean[kStepFeatures], std[kStepFeatures];
    compute_stats(mean, std);

    for (int j = 0; j < kStepFeatures; ++j) {
        model_input[idx++] = quantize_input(mean[j]);
    }
    for (int j = 0; j < kStepFeatures; ++j) {
        model_input[idx++] = quantize_input(std[j]);
    }

    return idx;
}

void add_step(float new_step[kStepFeatures], DateTime &lastdt, DateTime &curdt) {

    if (is_next_minute(lastdt, curdt)) {
        if (window_size == 30) {
            for (int i = 0; i < kStepFeatures; ++i) {
            running_sum[i] -= window[window_idx][i];
            running_sum_sq[i] -= window[window_idx][i] * window[window_idx][i];
        }
        }
        else {
            window_size++;
        }
    }
    else {
        window_size = 1;
        for (int i = 0; i < kStepFeatures; ++i) {
            running_sum[i] = 0;
            running_sum_sq[i] = 0;
        }
    }

    for (int i = 0; i < kStepFeatures; ++i) {
        window[window_idx][i] = new_step[i];
        running_sum[i]    += new_step[i];
        running_sum_sq[i] += new_step[i] * new_step[i];
    }

    window_idx = (window_idx + 1) % kWindowSize;
}

void prepare_input(DateTime &dt) {
    if (window_size <= 0) return;

    int idx = 0;

    for (int i = 0; i < kWindowSize; ++i) {
        int row = (window_idx + i) % kWindowSize;  // oldest -> newest
        for (int j = 0; j < kStepFeatures; ++j) {
            model_input[idx++] = quantize_input(window[row][j]);
        }
    }
    idx = engineer_features(dt, model_input, idx);
}

void setup() {
    Serial.begin(115200);

    const tflite::Model* model = tflite::GetModel(model_quantized_mlp_tflite);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Model schema mismatch!");
        while (true) {}
    }

    static tflite::AllOpsResolver resolver;

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kArenaSize, nullptr);

    interpreter = &static_interpreter;

    TfLiteStatus alloc_status = interpreter->AllocateTensors();
    if (alloc_status != kTfLiteOk) {
        Serial.println("AllocateTensors() failed");
        while (true) {}
    }

    input  = interpreter->input(0);
    output = interpreter->output(0);

    delay(2000);
    Serial.print("Arena used: ");
    Serial.println(interpreter->arena_used_bytes());

    Serial.println("READY");
}

int8_t run_inference(int8_t features[]) {
    // Copy int8 features into TFLite input tensor
    memcpy(input->data.int8, features, kNumFeatures);

    // Run model
    uint32_t t0 = micros();
    interpreter->Invoke();
    uint32_t t1 = micros();

    last_inference_time = t1 - t0;
    
    return output->data.int8[0];
}

void loop() {
    static char buffer[400];
    static int idx = 0;

    while (Serial.available()) {
        char c = Serial.read();

        // End of line → process
        if (c == '\n') {
            buffer[idx] = '\0';
            idx = 0;

            char* tok = strtok(buffer, ",");
            int count = 0;
            float step[kStepFeatures];
            char date_str[13];  // YYYYMMDDHHMM + '\0'

            while (tok) {
                if (count < kStepFeatures) {
                    step[count++] = atof(tok);
                } else if (count == kStepFeatures) {
                    // copy date string
                    strncpy(date_str, tok, 12);
                    date_str[12] = '\0';
                    count++;
                }
                tok = strtok(nullptr, ",");
            }

            if (count == kStepFeatures + 1) {   
                // parse date
                if (!parse_datetime(date_str, curdt)) {
                    Serial.println("Couldn't parse date.");
                    continue;
                }

                add_step(step, lastdt, curdt);

                if (window_size == 30) {
                    prepare_input(curdt);
                    int8_t out = run_inference(model_input);
                    Serial.println(inverse_transform(dequantize_output(out)), 6);
                    Serial.print("Inference (us): ");
                    Serial.println(last_inference_time);
                }
                else {
                    Serial.println("Collecting a lag window...");
                }

                lastdt = curdt;
            } else {
                Serial.println("ERR");
            }

        } else {
            if (idx < sizeof(buffer) - 1)
                buffer[idx++] = c;
        }
    }
}