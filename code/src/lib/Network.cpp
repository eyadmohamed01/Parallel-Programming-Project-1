#include <Network.h>

#include <iostream>
#include <stdexcept>

namespace dnn {


static void checkSizes(const std::vector<Layer*>& layers, const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& actualOutputs){
    if(layers.empty()){
        return;
    }
    const std::vector<std::vector<double>>& firstLayerWeights = layers[0]->getWeights();
    std::size_t inputSize = firstLayerWeights.empty() ? 0 : firstLayerWeights[0].size();
    std::size_t outputSize = layers.back() -> getBias().size();
    for(std::size_t i = 0; i< inputs.size(); i++){
        if(inputs[i].size() < inputSize || actualOutputs[i].size() < outputSize){
            throw std::invalid_argument{"Input or output smaller than layer"};
        }
    }
}

Network::Network(std::vector<std::tuple<std::vector<std::vector<double>>, std::vector<double>, ActivationFunction*>> layerParameters, LossFunction* lossFunction) : ownedLossFunction(lossFunction){
    for(std::size_t i = 0; i < layerParameters.size(); i++){
        if(std::get<0>(layerParameters[i]).empty()){
            for(std::size_t j = 0; j < layerParameters.size(); j++){
                delete std::get<2>(layerParameters[j]);
            }
            delete ownedLossFunction;
            throw std::invalid_argument{"Layer without weights"};
        }
    }

    for(std::size_t i = 0; i < layerParameters.size(); i++){
        std::vector<std::vector<double>> & weights = std:: get<0>(layerParameters[i]);
        Layer* layer = nullptr;
        try{
            layer = new Layer(layers.size(), nextSeed, weights[0].size(), weights.size(), std::get<2>(layerParameters[i]));
            std::get<2>(layerParameters[i]) = nullptr; 
            nextSeed++;
            layer->setParameters(weights, std::get<1>(layerParameters[i]));
            layers.push_back(layer);
        } catch (const std::exception& e){
            delete layer;
            for(std::size_t j = 0; j < layerParameters.size(); j++){
                delete layers[j];
            }
            for(std::size_t j = 0; j < layerParameters.size(); j++){
                delete std::get<2>(layerParameters[j]);
            }
            delete ownedLossFunction;
            throw;
        }

        nextSeed++;

        layer->setParameters(weights, std::get<1>(layerParameters[i]));
        layers.push_back(layer);

    }

}

Network::~Network(){
    for(std::size_t i = 0; i < layers.size(); i++){
        delete layers[i];
    }
    delete ownedLossFunction;
}

Network& Network::addLayer(uint64_t inputDim, uint64_t outputDim, ActivationFunction* activationFunction){
    Layer* layer = nullptr;
    try{
        layer = new Layer(layers.size(), nextSeed, inputDim, outputDim, activationFunction);
    } catch (const std::exception& e){
        delete activationFunction;
        throw;
    }
    nextSeed++;
    try{
        layer->init();
        layers.push_back(layer);
    } catch(const std::exception& e){
        delete layer;
        throw;
    }
    
    return *this;
} 

const std::vector<double>&Network::getLayerInput(uint64_t layerIndex) const{
    if(layerIndex == 0){
        return initialInput;
    }
    return layers.at(layerIndex - 1) ->getActivationOutput();
}

void Network::fullForwardPropagation(const std::vector<double>& input){

    initialInput = input;
    for(std::size_t i = 0; i < layers.size(); i++){
        layers[i]->forwardPropagation(getLayerInput(i));
    }

    if(layers.empty()){
        output =initialInput;
    } else{
        output = layers.back()->getActivationOutput();
    }

}

void Network::fullBackwardPropagation(const std::vector<double>& predictedOutput, const std::vector<double>& actualOutput){

    if(ownedLossFunction == nullptr){
        throw std::logic_error{"No loss function assigned"};
    }

    std::vector<double> dACurrent = ownedLossFunction ->getGradient(predictedOutput, actualOutput);

    for(int i = static_cast<int>(layers.size()) -1; i >= 0; i--){
        layers[i]->backwardPropagation(dACurrent, getLayerInput(i));
        dACurrent = layers[i]->getDPreviousLayerOutput();
    }
}

void Network::trainBatch(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& actualOutputs, std::size_t batchSize, int epochs, double learningRate){

    if(ownedLossFunction == nullptr){
        throw std::logic_error{"No loss function assigned"};
    }

    if(inputs.empty() || inputs.size() != actualOutputs.size()){
        throw std::invalid_argument{"Inputs and actualOutputs must be same size and not be empty"};
    }

    if(batchSize == 0){
        throw std::invalid_argument{"Batch size can not be zero"};
    }
    checkSizes(layers, inputs, actualOutputs);

    costHistory.clear();
    accuracyHistory.clear();

    for(int epoch = 0; epoch < epochs; epoch++){
        double epochCost = 0.0;
        double epochAccuracy = 0.0;

        for(std::size_t i = 0; i < inputs.size(); i++){
            fullForwardPropagation(inputs[i]);
            epochCost = epochCost + ownedLossFunction->getCostValue(output, actualOutputs[i]);
            epochAccuracy = epochAccuracy + ownedLossFunction-> getAccuracyValue(output, actualOutputs[i]);
            fullBackwardPropagation(output, actualOutputs[i]);

            if(i%batchSize == 0){
                for(std::size_t j = 0; j < layers.size(); j++){
                    layers[j]->commitToWeights(learningRate);
                }
            }
        }

        for(std::size_t j =0; j < layers.size(); j++){
            layers[j]->commitToWeights(learningRate);
        }

        costHistory.push_back(epochCost / inputs.size());
        accuracyHistory.push_back(epochAccuracy / inputs.size());

    }

}
double Network::computeAccuracy(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& actualOutputs){

    if(ownedLossFunction == nullptr){
        throw std::logic_error{"No loss function assigned"};
    }

    if(inputs.empty()|| inputs.size() != actualOutputs.size()){
        throw std::invalid_argument{"Inputs and actualOutputs must be same size and not be empty"};
    }

    checkSizes(layers, inputs, actualOutputs);

    double totalCorrect = 0.0;
    for(std::size_t i= 0; i < inputs.size(); i++){
        fullForwardPropagation(inputs[i]);
        totalCorrect = totalCorrect + ownedLossFunction->getAccuracyValue(output, actualOutputs[i]);
    }

    return totalCorrect / inputs.size();
}



void Network::setLossFunction(LossFunction* lossFunction) {
    delete this->ownedLossFunction;
    this->ownedLossFunction = lossFunction;
}

const LossFunction* Network::getLossFunction() const {
    return ownedLossFunction;
}

const std::vector<double>& Network::getOutput() const {
    return output;
}

const std::vector<double>& Network::getCostHistory() const {
    return costHistory;
}

const std::vector<double>& Network::getAccuracyHistory() const {
    return accuracyHistory;
}

const std::vector<Layer*>& Network::getLayers() const {
    return layers;
}

void Network::setLayers(std::vector<Layer*> newLayers) {
    for (Layer* layer : layers) {
        delete layer;
    }
    layers = std::move(newLayers);
    initialInput.clear();
    output.clear();
    costHistory.clear();
    accuracyHistory.clear();
}

}
